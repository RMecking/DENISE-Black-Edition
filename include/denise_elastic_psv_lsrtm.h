#ifndef DENISE_ELASTIC_PSV_LSRTM_H
#define DENISE_ELASTIC_PSV_LSRTM_H

#include <stddef.h>
#include "denise_elastic_psv_migration.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * A-2 elastic P/SV LSRTM on the M9 Born operator (docs/abb_a2_lsrtm.md).
 *
 *   min_y 1/2 || J M y - d_refl ||^2,   delta m = M y,
 *   M = diag(T (W + eps)^(-1/2)) per class (lambda, mu), M_mu = 0 in fluid,
 *   d_refl = d - F(m0) (data_residual = 1) or d (data_residual = 0),
 *   optionally weighted by a top mute W built from F(m0) (independent of
 *   the image, so the problem stays linear).
 *
 * CGLS with a fixed number of iterations. The operator is reached only
 * through the backend table below; serial CPU, collective MPI and CUDA
 * provide one backend each. Arrays are local: the full grid for serial and
 * CUDA, the OWNED compact tile for MPI (row-major [ny][nx]).
 */

struct denise_elastic_psv_lsrtm_backend {
    void *state;
    size_t cells;   /* local model cells */
    int shot_count;
    size_t (*data_count)(void *state, int shot);  /* local data values */
    /* Prepare the shot's background; background_data (local) may be NULL. */
    int (*open)(void *state, int shot, float *background_data);
    int (*apply_j)(void *state, const float *delta_lambda, const float *delta_mu, float *data);
    int (*apply_jt)(void *state, const float *data, double *image_lambda, double *image_mu);
    /* Overwrite every non-NULL map with this shot's illumination (local). */
    int (*illuminate)(void *state, double *w_common, double *w_lambda, double *w_mu);
    int (*close)(void *state);
    /* In-place global sum of count values (identity for one rank). */
    int (*sum)(void *state, double *values, int count);
    /* Global eps = kappa * median(w) over the whole grid. */
    int (*epsilon)(void *state, const double *w, double kappa, double *eps);
    const char *(*error)(void *state);
    /* B4-W: signed offset x_r - x_s in m of every local trace of the shot,
     * in local data order. Needed only with the window (may be NULL). */
    int (*trace_offsets)(void *state, int shot, double *offset);
};

struct denise_elastic_psv_lsrtm_options {
    int iterations;          /* 0: one Jᵀ pass only (RTM with chosen data) */
    int data_residual;       /* 1: d - F(m0) */
    int precondition;        /* 0 none, 1 common map, 2 lambda/mu maps */
    double kappa;            /* eps = kappa * median, > 0 with precondition */
    const double *taper;     /* local receiver taper T, NULL = 1 */
    const float *mu;         /* local background mu (fluid: mu == 0) */
    int want_common_map;     /* also return W (A-1 illumination) */
    /* Top mute (records 160-163): W(t) per trace from the first arrival of
     * F(m0); objective 1/2 ||W (J M y - d_refl)||^2, pass 0 = J^T W^2 d_refl. */
    int topmute;
    double mute_threshold;   /* a in (0, 1): pick at a * max_t(|F_vx| + |F_vy|) */
    double mute_shift;       /* Delta >= 0 in s */
    double mute_taper;       /* L >= 0 in s, sin^2 ramp */
    int nt;                  /* time samples per trace (for the mute) */
    double dt;               /* sample interval in s (for the mute) */
    /* B4-W window (records 187-193, docs/abb_b4w_window.md). With window = 0
     * the weight is exactly the top mute above. With window = 1 (needs
     * topmute = 1) the weight of a trace with offset h becomes
     *   W(t, h) = W_top(t; pick + shift(h), mute_taper) * W_off(|h|),
     *   shift(h) = min(mute_shift + shift_slope * max(|h| - shift_knee, 0), shift_max),
     * W_off = 1 on [offset_min, offset_max] with cos^2 ramps of length
     * offset_taper outside (taper 0: hard band [min, max)); offset_max = 0
     * means no upper limit, shift_max = 0 no cap. Applied wherever the mute
     * acts (start residual, J and J^T steps, true residual). */
    int window;
    double offset_min;       /* m, >= 0 */
    double offset_max;       /* m, 0 or > offset_min */
    double offset_taper;     /* m, >= 0 */
    double shift_slope;      /* s/m, >= 0 */
    double shift_knee;       /* m, >= 0 */
    double shift_max;        /* s, 0 or >= mute_shift */
    /* Control shots (record 194): shot n (1-based) with n % stride == stride / 2
     * is held out of J^T, J M p in the step and the illumination; its windowed
     * residual is carried along. 0 = off; needs iterations > 0, stride >= 2. */
    int control_stride;
    /* QC gathers (record 195): for shot n with n % stride == 0 return the
     * weight, F(m0) and J dm of the final image. 0 = off; needs iterations > 0. */
    int qc_stride;
};

struct denise_elastic_psv_lsrtm_result {
    size_t cells;
    double *image_lambda_raw;  /* sum_s J_s^T d_used (local) */
    double *image_mu_raw;
    double *w_common, *w_lambda, *w_mu;   /* local maps, NULL if not computed */
    double eps_common, eps_lambda, eps_mu;
    int iterations_done;
    double *iterate_lambda;    /* iterations_done * cells, delta m after iteration k */
    double *iterate_mu;
    double *misfit;            /* iterations_done + 1 values: 1/2 ||r_k||^2 */
    double *adjoint_relative;  /* per iteration |<Jp,r> - <p,J^T r>| / max(|.|) */
    double true_misfit;        /* 1/2 ||d_refl - J delta m||^2 after the loop */
    int stopped;               /* 1: residual increased, loop halted */
    /* B4-W control shots: iterations_done + 1 values 1/2 ||r_c||^2 over the
     * held-out shots, r_c = W d_refl - W J dm_k, and the true value at the end. */
    int control_shots;
    double *control_misfit;
    double control_true_misfit;
    /* B4-W QC gathers: qc_count blocks of the shot's local data_count values,
     * [t][r][vx,vy]; qc_shot holds the 0-based shot index. */
    int qc_count;
    int *qc_shot;
    float **qc_weight, **qc_background, **qc_born;
};

const char *denise_elastic_psv_lsrtm_last_error(void);

/* Generic CGLS over a backend; data[s] are the local input traces of shot s. */
int denise_elastic_psv_lsrtm_run(
    const struct denise_elastic_psv_lsrtm_backend *backend,
    const float *const *data,
    const struct denise_elastic_psv_lsrtm_options *options,
    struct denise_elastic_psv_lsrtm_result *result);

void denise_elastic_psv_lsrtm_result_destroy(struct denise_elastic_psv_lsrtm_result *result);

/* Receiver taper on the global grid: T = min_k T_k,
 * T_k = f + (1-f) sin^2(pi r / (2R)) for r < R, else 1; r = DH * cell distance. */
int denise_elastic_psv_receiver_taper(
    int nx, int ny, double dh, int receiver_count,
    const int *receiver_i, const int *receiver_j,
    double radius, double floor_value, double *taper);

/* B4-W trace offsets of a request shot: offset[k] = DH (receiver_i[k] - source_i)
 * in m (grid positions, all receivers in request order). */
int denise_elastic_psv_lsrtm_request_offsets(
    const struct denise_elastic_psv_migration_request *request, int shot, double *offset);

/* Serial CPU entry: same request as denise_elastic_psv_migrate(). */
int denise_elastic_psv_lsrtm(
    const struct denise_elastic_psv_migration_request *request,
    const struct denise_elastic_psv_lsrtm_options *options,
    struct denise_elastic_psv_lsrtm_result *result);

#ifdef __cplusplus
}
#endif

#endif
