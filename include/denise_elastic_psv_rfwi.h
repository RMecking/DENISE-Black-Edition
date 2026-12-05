#ifndef DENISE_ELASTIC_PSV_RFWI_H
#define DENISE_ELASTIC_PSV_RFWI_H

#include <stddef.h>
#include "denise_elastic_psv_born.h"
#include "denise_elastic_psv_lsrtm.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * A-3 elastic reflection FWI v1 on the M9 Born operator
 * (docs/abb_a3_rfwi.md). Form B with frozen weights:
 *
 *   E(z, y) = 1/2 || W (J(m(z)) M y - d_R) ||^2,
 *   d_R = d - F(m_start), W (top mute) and M (A-2 preconditioner incl.
 *   receiver taper) built once on m_start,
 *   V = V_start + M_w S z  (S: separable truncated Gaussian, M_w: no update
 *   where mu_start == 0).
 *
 * Alternating cycles: image by CGLS continued from the stored image, exact
 * partial gradient in z at fixed y, Armijo backtracking at fixed y, image
 * continuation at the accepted model with a check that E does not rise.
 * Serial CPU only in this version; the backend extends the A-2 backend.
 */

enum denise_elastic_psv_rfwi_mode {
    DENISE_RFWI_VP_FIXED_RATIO = 0,  /* "Vp mit festem Vp/Vs" */
    DENISE_RFWI_VP_ONLY = 1,         /* "Vp frei, Vs fest" */
    DENISE_RFWI_VP_VS = 2            /* "Vp und Vs unabhaengig" */
};

struct denise_elastic_psv_rfwi_backend {
    struct denise_elastic_psv_lsrtm_backend base;
    /* Background used by every later base.open(); arrays are copied. */
    int (*set_model)(void *state, const float *lambda, const float *mu);
    int (*apply_j_retain)(void *state, const float *delta_lambda,
                          const float *delta_mu, float *data);
    int (*gradient)(void *state, const float *residual,
                    const struct denise_elastic_psv_born_gradient_terms *terms);
};

struct denise_elastic_psv_rfwi_options {
    /* A-2 settings for d_R, W and M; iterations = initial CGLS steps (154),
     * data_residual must be 1, mu = start mu. */
    struct denise_elastic_psv_lsrtm_options lsrtm;
    int cycles;          /* record 164, >= 1 */
    double sigma;        /* record 165, smoothing length in m, > 0 */
    int mode;            /* record 166 */
    double step;         /* record 167, max relative velocity change, (0, 0.2] */
    int cgls_steps;      /* record 168, CGLS steps per cycle, >= 1 */
    int nx, ny;          /* grid of the smoothing (serial: whole model) */
    double dh, dt;       /* for S and the CFL check */
    const float *lambda0, *mu0, *rho;  /* start model */
};

/* What one cycle reports; arrays are valid during the callback only. */
struct denise_elastic_psv_rfwi_cycle {
    int cycle;                  /* 1-based */
    double e_a0, e_a1;          /* before / after the image step */
    double e_c;                 /* after the background step */
    double e_d;                 /* after the check (image continuation) */
    int image_accepted;         /* image step of this cycle kept */
    int n_eff;                  /* accepted CGLS steps so far, incl. 154 */
    double alpha;               /* accepted step (0 if none) */
    int trials;
    double max_dv;              /* max relative velocity change of the step */
    int background_accepted;
    int accepted_total;
    int check_passed;
    double rho;                 /* normal-equation residual at the stored image */
    double norm_as1, norm_ats0, norm_h, norm_gz;
    int params;                 /* 1 or 2 parameter classes */
    const float *lambda, *mu;   /* background after the cycle */
    const double *vp, *vs;
    const double *image_lambda, *image_mu;  /* b = M y after the cycle */
    const double *grad_z;                   /* params * cells, at the cycle's gradient */
    const double *term_as1, *term_ats0, *term_h; /* params * cells, before S^T */
};

typedef int (*denise_elastic_psv_rfwi_callback)(
    void *user, const struct denise_elastic_psv_rfwi_cycle *cycle);

enum denise_elastic_psv_rfwi_stop {
    DENISE_RFWI_STOP_CYCLES = 1,
    DENISE_RFWI_STOP_NO_STEP = 2,
    DENISE_RFWI_STOP_CHECK = 3
};

struct denise_elastic_psv_rfwi_result {
    int cycles_done;
    int stop_reason;
    double e_initial;           /* 1/2 ||W d_R||^2 */
    double s0_norm;             /* ||M J^T W^2 d_R|| at m_start (rho denominator) */
};

const char *denise_elastic_psv_rfwi_last_error(void);

/* Problem object: pass 0 at construction (d_R, W, M, initial raw image). */
struct denise_elastic_psv_rfwi;
int denise_elastic_psv_rfwi_create(const struct denise_elastic_psv_rfwi_backend *backend,
                                   const float *const *data,
                                   const struct denise_elastic_psv_rfwi_options *options,
                                   struct denise_elastic_psv_rfwi **problem);
void denise_elastic_psv_rfwi_destroy(struct denise_elastic_psv_rfwi **problem);
int denise_elastic_psv_rfwi_params(const struct denise_elastic_psv_rfwi *problem);

/* Building blocks (also used by the gate tests). z and y are params*cells
 * and 2*cells doubles ([lambda|mu] for y). */
int denise_elastic_psv_rfwi_model(const struct denise_elastic_psv_rfwi *problem,
                                  const double *z, float *lambda, float *mu,
                                  double *vp, double *vs);
/* g_z = S^T M_w chain(g_lambda, g_mu) at the model m(z) (no wave propagation). */
int denise_elastic_psv_rfwi_chain(const struct denise_elastic_psv_rfwi *problem,
                                  const double *z, const double *g_lambda,
                                  const double *g_mu, double *g_z);
int denise_elastic_psv_rfwi_objective(struct denise_elastic_psv_rfwi *problem,
                                      const double *z, const double *y, double *e);
/* Partial gradient at fixed y: E, g_z and the three terms before S^T
 * (params*cells each, may be NULL), rho (may be NULL). */
int denise_elastic_psv_rfwi_gradient(struct denise_elastic_psv_rfwi *problem,
                                     const double *z, const double *y, double *e,
                                     double *g_z, double *term_as1, double *term_ats0,
                                     double *term_h, double *rho);
int denise_elastic_psv_rfwi_run(struct denise_elastic_psv_rfwi *problem,
                                denise_elastic_psv_rfwi_callback callback, void *user,
                                struct denise_elastic_psv_rfwi_result *result);

/* Smoothing S and its explicit transpose on an nx*ny grid. */
int denise_elastic_psv_rfwi_smooth(int nx, int ny, double dh, double sigma,
                                   int transpose, const double *in, double *out);

/* Serial CPU backend and entry. */
int denise_elastic_psv_rfwi_serial(const struct denise_elastic_psv_migration_request *request,
                                   const struct denise_elastic_psv_rfwi_options *options,
                                   denise_elastic_psv_rfwi_callback callback, void *user,
                                   struct denise_elastic_psv_rfwi_result *result);
/* The same serial backend for tests (create/destroy the problem yourself). */
int denise_elastic_psv_rfwi_serial_problem(const struct denise_elastic_psv_migration_request *request,
                                           const struct denise_elastic_psv_rfwi_options *options,
                                           struct denise_elastic_psv_rfwi **problem);

#ifdef __cplusplus
}
#endif

#endif
