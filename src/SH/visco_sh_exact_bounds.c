/* SH-SCHRANKEN-01 (docs/sh_schranken_01_contract.md 3-5): free cells,
 * blocked cells, projection and executed step of the projected Vs bounds in
 * the exact visco-SH FWI.  No err(); every status is returned. */
#include "fd.h"
#include "visco_psv_exact_bounds.h"
#include "visco_sh_exact_bounds.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ny rows of nx values, 1-based, zeroed; one block. */
static float **bounds_field(int nx, int ny) {
    float **rows = (float **)malloc((size_t)(ny + 1) * sizeof(float *));
    int j;

    if (rows == NULL) return NULL;
    rows[0] = (float *)calloc((size_t)nx * (size_t)ny, sizeof(float));
    if (rows[0] == NULL) { free(rows); return NULL; }
    for (j = 1; j <= ny; ++j) rows[j] = rows[0] + (size_t)(j - 1) * nx - 1;
    return rows;
}

static void bounds_field_free(float ***field) {
    if (*field != NULL) { free((*field)[0]); free(*field); }
    *field = NULL;
}

static int bounds_agree(int local_failure) {
    int any_failure = 1;

    if (MPI_Allreduce(&local_failure, &any_failure, 1, MPI_INT, MPI_MAX,
                      denise_sh_group_comm()) != MPI_SUCCESS) return -2;
    return any_failure ? -1 : 0;
}

void visco_sh_exact_bounds_free(struct visco_sh_exact_bounds *b) {
    if (b == NULL) return;
    bounds_field_free(&b->free_cells);
    bounds_field_free(&b->blocked);
    bounds_field_free(&b->grad_masked);
    bounds_field_free(&b->previous);
    memset(b, 0, sizeof(*b));
}

int visco_sh_exact_bounds_init(struct visco_sh_exact_bounds *b, int nx, int ny,
        float lower, float upper, float **update_mask,
        int (*is_air)(int i, int j)) {
    int i, j, status, bad;

    bad = (b == NULL) || (nx < 1) || (ny < 1) || (update_mask == NULL) ||
          !isfinite(lower) || !isfinite(upper) || !(lower > 0.0f) ||
          !(lower < upper);
    if ((status = bounds_agree(bad)) != 0) return status;
    b->nx = nx;
    b->ny = ny;
    b->lower = lower;
    b->upper = upper;
    b->free_cells = bounds_field(nx, ny);
    b->blocked = bounds_field(nx, ny);
    b->grad_masked = bounds_field(nx, ny);
    b->previous = bounds_field(nx, ny);
    bad = (b->free_cells == NULL) || (b->blocked == NULL) ||
          (b->grad_masked == NULL) || (b->previous == NULL);
    if ((status = bounds_agree(bad)) != 0) {
        visco_sh_exact_bounds_free(b);
        return status;
    }
    for (j = 1; j <= ny; ++j)
        for (i = 1; i <= nx; ++i)
            b->free_cells[j][i] = (update_mask[j][i] == 1.0f) &&
                    ((is_air == NULL) || !is_air(i, j)) ? 1.0f : 0.0f;
    return 0;
}

int visco_sh_exact_bounds_check_start(const struct visco_sh_exact_bounds *b,
        float **base, int pos_x, int pos_y, int nxg,
        struct visco_sh_exact_bounds_outside *outside) {
    double first, global_first, value, global_value;
    long count = 0, global_count;
    int i, j, status;

    status = bounds_agree((b == NULL) || (b->free_cells == NULL) ||
                          (base == NULL) || (outside == NULL) || (nxg < 1));
    if (status != 0) return status;
    first = HUGE_VAL;
    value = 0.0;
    for (j = 1; j <= b->ny; ++j)
        for (i = 1; i <= b->nx; ++i) {
            double place;
            if (b->free_cells[j][i] != 1.0f) continue;
            if ((base[j][i] >= b->lower) && (base[j][i] <= b->upper)) continue;
            ++count;
            place = ((double)pos_y * b->ny + (j - 1)) * nxg +
                    ((double)pos_x * b->nx + (i - 1));
            if (place < first) { first = place; value = (double)base[j][i]; }
        }
    if (MPI_Allreduce(&count, &global_count, 1, MPI_LONG, MPI_SUM,
                      denise_sh_group_comm()) != MPI_SUCCESS) return -2;
    if (MPI_Allreduce(&first, &global_first, 1, MPI_DOUBLE, MPI_MIN,
                      denise_sh_group_comm()) != MPI_SUCCESS) return -2;
    if (first != global_first) value = 0.0;
    if (MPI_Allreduce(&value, &global_value, 1, MPI_DOUBLE, MPI_SUM,
                      denise_sh_group_comm()) != MPI_SUCCESS) return -2;
    memset(outside, 0, sizeof(*outside));
    outside->count = global_count;
    if (global_count > 0) {
        long place = (long)global_first;
        outside->i = (int)(place % nxg) + 1;
        outside->j = (int)(place / nxg) + 1;
        outside->value = (float)global_value;
    }
    return 0;
}

int visco_sh_exact_bounds_block(struct visco_sh_exact_bounds *b, float **base,
        float **gradient, struct visco_sh_exact_bounds_counts *counts) {
    long local[3] = {0, 0, 0}, global[3];
    int i, j, status;

    status = bounds_agree((b == NULL) || (b->free_cells == NULL) ||
                          (base == NULL) || (gradient == NULL) ||
                          (counts == NULL));
    if (status != 0) return status;
    for (j = 1; j <= b->ny; ++j) {
        for (i = 1; i <= b->nx; ++i) {
            float g = gradient[j][i];
            int is_free = (b->free_cells[j][i] == 1.0f);
            int blocked = is_free && visco_psv_exact_bounds_blocked(
                    base[j][i], b->lower, b->upper, g);

            b->blocked[j][i] = blocked ? 1.0f : 0.0f;
            b->grad_masked[j][i] = blocked ? 0.0f : g;
            if (!is_free) continue;
            local[0]++;
            local[1] += blocked;
            local[2] += !blocked && (g != 0.0f);
        }
    }
    if (MPI_Allreduce(local, global, 3, MPI_LONG, MPI_SUM,
                      denise_sh_group_comm()) != MPI_SUCCESS) return -2;
    counts->free_cells = global[0];
    counts->blocked = global[1];
    counts->movable = global[2];
    return 0;
}

int visco_sh_exact_bounds_count_at(const struct visco_sh_exact_bounds *b,
        float **model, long at[2]) {
    long local[2] = {0, 0};
    int i, j;

    for (j = 1; j <= b->ny; ++j)
        for (i = 1; i <= b->nx; ++i) {
            if (b->free_cells[j][i] != 1.0f) continue;
            local[0] += (model[j][i] <= b->lower);
            local[1] += (model[j][i] >= b->upper);
        }
    return (MPI_Allreduce(local, at, 2, MPI_LONG, MPI_SUM,
                          denise_sh_group_comm()) == MPI_SUCCESS) ? 0 : -2;
}

/* Norm accumulation of the class scaling: sum of squares or maximum. */
static double bounds_norm_add(double sum, float value, int scaling_mode) {
    double v = (double)value;

    if (scaling_mode == 1) return sum + v * v;
    return (fabs(v) > sum) ? fabs(v) : sum;
}

int visco_sh_exact_bounds_finish_step(const struct visco_sh_exact_bounds *b,
        float **step, float **update_mask, int scaling_mode) {
    double local[2] = {0.0, 0.0}, norm[2], factor;
    double cells[2] = {0.0, 0.0}, global_cells[2];
    int i, j, status;

    status = bounds_agree((b == NULL) || (b->blocked == NULL) ||
                          (step == NULL) || (update_mask == NULL) ||
                          ((scaling_mode != 1) && (scaling_mode != 2)));
    if (status != 0) return status;
    for (j = 1; j <= b->ny; ++j) {
        for (i = 1; i <= b->nx; ++i) {
            if (update_mask[j][i] != 1.0f) continue;
            cells[0] += 1.0;
            local[0] = bounds_norm_add(local[0], step[j][i], scaling_mode);
            if (b->blocked[j][i] == 1.0f) { step[j][i] = 0.0f; continue; }
            cells[1] += 1.0;
            local[1] = bounds_norm_add(local[1], step[j][i], scaling_mode);
        }
    }
    if (MPI_Allreduce(cells, global_cells, 2, MPI_DOUBLE, MPI_SUM,
                      denise_sh_group_comm()) != MPI_SUCCESS) return -2;
    if (MPI_Allreduce(local, norm, 2, MPI_DOUBLE,
                      (scaling_mode == 1) ? MPI_SUM : MPI_MAX,
                      denise_sh_group_comm()) != MPI_SUCCESS) return -2;
    if (!isfinite(norm[0]) || !isfinite(norm[1])) return -1;
    if (!(norm[1] > 0.0)) return 0;         /* zero direction: no step */
    factor = (scaling_mode == 1)
             ? sqrt((norm[0] / global_cells[0]) / (norm[1] / global_cells[1]))
             : norm[0] / norm[1];
    if (!isfinite(factor)) return -1;
    for (j = 1; j <= b->ny; ++j)
        for (i = 1; i <= b->nx; ++i)
            if (update_mask[j][i] == 1.0f)
                step[j][i] = (float)(factor * (double)step[j][i]);
    return 0;
}

int visco_sh_exact_bounds_project_trial(void *context,
        const struct visco_sh_exact_trial_state_request *trial) {
    const struct visco_sh_exact_bounds *b =
            (const struct visco_sh_exact_bounds *)context;
    int i, j;

    if ((b == NULL) || (b->free_cells == NULL) || (trial == NULL) ||
            (trial->nx != b->nx) || (trial->ny != b->ny)) return -1;
    for (j = 1; j <= b->ny; ++j) {
        for (i = 1; i <= b->nx; ++i) {
            float base = trial->base_primary[j][i];
            float step = trial->optimizer_step_primary[j][i];
            float candidate;

            if ((b->free_cells[j][i] != 1.0f) || (step == 0.0f) ||
                    (trial->alpha == 0.0f)) {
                trial->trial_primary[j][i] = base;
                continue;
            }
            /* same binary32 expression as the trial-state builder */
            candidate = base - trial->alpha * step;
            if (isnan(candidate)) return -1;
            trial->trial_primary[j][i] = (float)visco_psv_exact_bounds_project(
                    (double)candidate, b->lower, b->upper, NULL);
        }
    }
    return 0;
}

int visco_sh_exact_bounds_executed_step(const struct visco_sh_exact_bounds *b,
        const struct visco_sh_exact_trial_state_request *trial,
        float **gradient, struct visco_sh_exact_bounds_step *step) {
    double gts = 0.0;
    long local[3] = {0, 0, 0}, global[3];
    int i, j;

    for (j = 1; j <= b->ny; ++j) {
        for (i = 1; i <= b->nx; ++i) {
            float base = trial->base_primary[j][i];
            float now = trial->trial_primary[j][i];
            float candidate = base - trial->alpha *
                    trial->optimizer_step_primary[j][i];

            if (now != b->previous[j][i]) local[2]++;
            if ((b->free_cells[j][i] == 1.0f) &&
                    ((candidate < b->lower) || (candidate > b->upper)))
                local[1]++;
            if (now == base) continue;
            local[0]++;
            gts += (double)gradient[j][i] * ((double)now - (double)base);
        }
    }
    if (MPI_Allreduce(local, global, 3, MPI_LONG, MPI_SUM,
                      denise_sh_group_comm()) != MPI_SUCCESS) return -2;
    if (MPI_Allreduce(&gts, &step->gts, 1, MPI_DOUBLE, MPI_SUM,
                      denise_sh_group_comm()) != MPI_SUCCESS) return -2;
    step->changed = global[0];
    step->clamped = global[1];
    step->repeated = (global[2] == 0);
    return 0;
}

void visco_sh_exact_bounds_remember(struct visco_sh_exact_bounds *b,
        float **trial_primary) {
    int i, j;

    for (j = 1; j <= b->ny; ++j)
        for (i = 1; i <= b->nx; ++i)
            b->previous[j][i] = trial_primary[j][i];
}

int visco_sh_exact_bounds_count_resets(
        const struct visco_sh_exact_trial_state_request *trial,
        long resets[2]) {
    long local[2] = {0, 0};
    int i, j;

    for (j = 1; j <= trial->ny; ++j) {
        for (i = 1; i <= trial->nx; ++i) {
            float candidate = trial->base_primary[j][i] - trial->alpha *
                    trial->optimizer_step_primary[j][i];

            if ((trial->optimizer_step_primary[j][i] == 0.0f) ||
                    (trial->alpha == 0.0f)) continue;
            if (candidate < trial->primary_lower) local[0]++;
            else if (candidate > trial->primary_upper) local[1]++;
        }
    }
    if (MPI_Allreduce(local, resets, 2, MPI_LONG, MPI_SUM,
                      denise_sh_group_comm()) != MPI_SUCCESS) return -2;
    return 0;
}
