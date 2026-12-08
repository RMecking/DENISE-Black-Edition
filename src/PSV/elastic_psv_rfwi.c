/* A-3 elastic reflection FWI v1 on the M9 Born operator, serial CPU.
 * See include/denise_elastic_psv_rfwi.h and docs/abb_a3_rfwi.md.
 * J, J^T and the background gradient are reached only through the backend. */
#include "denise_elastic_psv_rfwi.h"
#include "denise_elastic_psv_migration.h"
#include "denise_elastic_psv_image_conditioning.h"
#include "elastic_psv_illumination_accumulate.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char rfwi_error[640];

static int rfwi_fail(const char *format, ...) {
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(rfwi_error, sizeof(rfwi_error), format, arguments);
    va_end(arguments);
    return -1;
}

const char *denise_elastic_psv_rfwi_last_error(void) {
    return rfwi_error[0] ? rfwi_error : "no A-3 RFWI error";
}

/* ------------------------------------------------------------------ */
/* Smoothing S = S_y S_x, truncated at 3 sigma, renormalised per output */
/* ------------------------------------------------------------------ */
static int smooth_1d(int n, int stride, int count, int count_stride, int radius,
                     const double *w, int transpose, const double *in, double *out) {
    int line, i, k;
    double *norm = malloc((size_t)n * sizeof(double));
    if (!norm) return -1;
    for (i = 0; i < n; ++i) {
        double s = 0.0;
        for (k = -radius; k <= radius; ++k)
            if (i + k >= 0 && i + k < n) s += w[k < 0 ? -k : k];
        norm[i] = s;
    }
    for (line = 0; line < count; ++line) {
        const double *a = in + (size_t)line * (size_t)count_stride;
        double *b = out + (size_t)line * (size_t)count_stride;
        for (i = 0; i < n; ++i) b[(size_t)i * stride] = 0.0;
        if (!transpose) {
            for (i = 0; i < n; ++i) {
                double s = 0.0;
                for (k = -radius; k <= radius; ++k)
                    if (i + k >= 0 && i + k < n) s += w[k < 0 ? -k : k] * a[(size_t)(i + k) * stride];
                b[(size_t)i * stride] = s / norm[i];
            }
        } else {
            for (i = 0; i < n; ++i) {
                double v = a[(size_t)i * stride] / norm[i];
                for (k = -radius; k <= radius; ++k)
                    if (i + k >= 0 && i + k < n) b[(size_t)(i + k) * stride] += w[k < 0 ? -k : k] * v;
            }
        }
    }
    free(norm);
    return 0;
}

int denise_elastic_psv_rfwi_smooth(int nx, int ny, double dh, double sigma,
                                   int transpose, const double *in, double *out) {
    int radius, k, status = 0;
    double *w, *tmp;
    size_t cells;
    if (nx < 1 || ny < 1 || !(dh > 0.0) || !(sigma > 0.0) || !isfinite(sigma) || !in || !out)
        return rfwi_fail("A-3 smoothing needs a grid, DH > 0, sigma > 0 and arrays");
    radius = (int)floor(3.0 * sigma / dh);
    cells = (size_t)nx * (size_t)ny;
    w = malloc((size_t)(radius + 1) * sizeof(double));
    tmp = malloc(cells * sizeof(double));
    if (!w || !tmp) { free(w); free(tmp); return rfwi_fail("A-3 smoothing cannot allocate"); }
    for (k = 0; k <= radius; ++k) {
        double x = (double)k * dh / sigma;
        w[k] = exp(-0.5 * x * x);
    }
    if (!transpose) {   /* S = S_y S_x */
        status = smooth_1d(nx, 1, ny, nx, radius, w, 0, in, tmp);
        if (!status) status = smooth_1d(ny, nx, nx, 1, radius, w, 0, tmp, out);
    } else {            /* S^T = S_x^T S_y^T */
        status = smooth_1d(ny, nx, nx, 1, radius, w, 1, in, tmp);
        if (!status) status = smooth_1d(nx, 1, ny, nx, radius, w, 1, tmp, out);
    }
    free(w); free(tmp);
    return status ? rfwi_fail("A-3 smoothing cannot allocate") : 0;
}

/* ------------------------------------------------------------------ */
/* Top mute, identical to the A-2 driver (elastic_psv_lsrtm.c)          */
/* ------------------------------------------------------------------ */
static void mute_picks(const float *f, size_t nrec, int nt, double a, double dt, double *pick) {
    size_t r;
    int k;
    for (r = 0; r < nrec; ++r) {
        double peak = 0.0, e;
        pick[r] = dt;
        for (k = 0; k < nt; ++k) {
            e = fabs((double)f[((size_t)k * nrec + r) * 2]) + fabs((double)f[((size_t)k * nrec + r) * 2 + 1]);
            if (e > peak) peak = e;
        }
        for (k = 0; k < nt; ++k) {
            e = fabs((double)f[((size_t)k * nrec + r) * 2]) + fabs((double)f[((size_t)k * nrec + r) * 2 + 1]);
            if (e >= a * peak) { pick[r] = (double)(k + 1) * dt; break; }
        }
    }
}

static double mute_weight(double t, double pick, double shift, double taper) {
    double u;
    if (t < pick + shift) return 0.0;
    if (!(taper > 0.0) || t >= pick + shift + taper) return 1.0;
    u = sin(3.14159265358979323846 * (t - pick - shift) / (2.0 * taper));
    return u * u;
}

static void apply_mute(float *buf, size_t nrec, int nt, const double *pick, double dt,
                       double shift, double taper) {
    size_t r;
    int k;
    for (k = 0; k < nt; ++k)
        for (r = 0; r < nrec; ++r) {
            double w = mute_weight((double)(k + 1) * dt, pick[r], shift, taper);
            size_t i = ((size_t)k * nrec + r) * 2;
            buf[i] = (float)((double)buf[i] * w);
            buf[i + 1] = (float)((double)buf[i + 1] * w);
        }
}

static double dot_f(const float *a, const float *b, size_t n) {
    double s = 0.0;
    size_t i;
    for (i = 0; i < n; ++i) s += (double)a[i] * (double)b[i];
    return s;
}

/* ------------------------------------------------------------------ */
/* Problem                                                              */
/* ------------------------------------------------------------------ */
struct denise_elastic_psv_rfwi {
    struct denise_elastic_psv_rfwi_backend b;
    struct denise_elastic_psv_rfwi_options o;
    void (*release)(void *state);
    size_t cells;
    int shots, params, mute;
    size_t *count;              /* data values per shot */
    float **dr;                 /* frozen d_R */
    float **r;                  /* W (d_R - J M y) at the current (z, y) */
    float **work;               /* trial / q buffers */
    double **pick;
    double *ml, *mm;            /* M per class (incl. receiver taper, fluid mu = 0) */
    double *s0l, *s0m;          /* M J^T W^2 d_R at m_start */
    double s0_norm, e_initial;
    double *vp0, *vs0, *kappa;  /* start velocities, Vp/Vs */
    unsigned char *solid;       /* M_w */
    float *lam, *mu;            /* model scratch */
    float *dl, *dm, *tmp;
    double *gl, *gm;            /* gradient scratch per shot */
    double *t[7];               /* term scratch (as1 l/m, ats0 l/m, h, jt l/m) */
    double *acc[7];             /* sums over shots */
};

int denise_elastic_psv_rfwi_params(const struct denise_elastic_psv_rfwi *p) {
    return p ? p->params : 0;
}

static int bfail(const struct denise_elastic_psv_rfwi *p, const char *what, int shot) {
    return rfwi_fail("A-3 %s failed for shot %d: %s", what, shot + 1,
                     p->b.base.error ? p->b.base.error(p->b.base.state) : "backend error");
}

void denise_elastic_psv_rfwi_destroy(struct denise_elastic_psv_rfwi **pointer) {
    struct denise_elastic_psv_rfwi *p;
    int s, k;
    if (!pointer || !*pointer) return;
    p = *pointer;
    for (s = 0; s < p->shots; ++s) {
        if (p->dr) free(p->dr[s]);
        if (p->r) free(p->r[s]);
        if (p->work) free(p->work[s]);
        if (p->pick) free(p->pick[s]);
    }
    free(p->dr); free(p->r); free(p->work); free(p->pick); free(p->count);
    free(p->ml); free(p->mm); free(p->s0l); free(p->s0m);
    free(p->vp0); free(p->vs0); free(p->kappa); free(p->solid);
    free(p->lam); free(p->mu); free(p->dl); free(p->dm); free(p->tmp);
    free(p->gl); free(p->gm);
    for (k = 0; k < 7; ++k) { free(p->t[k]); free(p->acc[k]); }
    if (p->release) p->release(p->b.base.state);
    free(p);
    *pointer = NULL;
}

/* Image b = M y as floats for the operator. */
static void image_floats(struct denise_elastic_psv_rfwi *p, const double *y) {
    size_t c;
    for (c = 0; c < p->cells; ++c) {
        p->dl[c] = (float)(p->ml[c] * y[c]);
        p->dm[c] = (float)(p->mm[c] * y[p->cells + c]);
    }
}

int denise_elastic_psv_rfwi_model(const struct denise_elastic_psv_rfwi *p, const double *z,
                                  float *lambda, float *mu, double *vp, double *vs) {
    size_t c, n;
    double *u = NULL, *us = NULL;
    if (!p || !z || !lambda || !mu) return rfwi_fail("A-3 model map received a null pointer");
    n = p->cells;
    u = malloc(n * sizeof(double));
    if (p->params == 2) us = malloc(n * sizeof(double));
    if (!u || (p->params == 2 && !us)) { free(u); free(us); return rfwi_fail("A-3 model map cannot allocate"); }
    if (denise_elastic_psv_rfwi_smooth(p->o.nx, p->o.ny, p->o.dh, p->o.sigma, 0, z, u) != 0
        || (us && denise_elastic_psv_rfwi_smooth(p->o.nx, p->o.ny, p->o.dh, p->o.sigma, 0, z + n, us) != 0)) {
        free(u); free(us); return -1;
    }
    for (c = 0; c < n; ++c) {
        double a, s, rho = p->o.rho[c];
        if (!p->solid[c]) {
            lambda[c] = p->o.lambda0[c]; mu[c] = p->o.mu0[c];
            if (vp) vp[c] = p->vp0[c];
            if (vs) vs[c] = p->vs0[c];
            continue;
        }
        a = p->vp0[c] + u[c];
        if (p->o.mode == DENISE_RFWI_VP_FIXED_RATIO) s = p->vs0[c] + u[c] / p->kappa[c];
        else if (p->o.mode == DENISE_RFWI_VP_ONLY) s = p->vs0[c];
        else s = p->vs0[c] + us[c];
        lambda[c] = (float)((double)p->o.lambda0[c]
                            + rho * ((a - p->vp0[c]) * (a + p->vp0[c]) - 2.0 * (s - p->vs0[c]) * (s + p->vs0[c])));
        mu[c] = (float)((double)p->o.mu0[c] + rho * (s - p->vs0[c]) * (s + p->vs0[c]));
        if (vp) vp[c] = a;
        if (vs) vs[c] = s;
    }
    free(u); free(us);
    return 0;
}

/* Bounds of a trial: positive Vs and bulk modulus in the solid, FD4 CFL. */
static int model_admissible(const struct denise_elastic_psv_rfwi *p, const double *vp,
                            const double *vs, const float *lambda, const float *mu) {
    size_t c;
    double vmax = 0.0;
    for (c = 0; c < p->cells; ++c) {
        double speed2 = ((double)lambda[c] + 2.0 * (double)mu[c]) / (double)p->o.rho[c];
        if (p->solid[c]) {
            if (!(vs[c] > 0.0) || !(vp[c] * vp[c] > 4.0 / 3.0 * vs[c] * vs[c]) || !(mu[c] > 0.0f)
                || !((double)lambda[c] + 2.0 / 3.0 * (double)mu[c] > 0.0))
                return 0;
        }
        if (!(speed2 > 0.0) || !isfinite(speed2)) return 0;
        if (sqrt(speed2) > vmax) vmax = sqrt(speed2);
    }
    return p->o.dt * vmax * sqrt(2.0) * (29.0 / 12.0) / p->o.dh < 2.0;
}

/* Data pass at the current backend model: J M y per shot.
 * want_residual: r[s] (or work[s]) = W (d_R - J M y); returns E. */
static int born_pass(struct denise_elastic_psv_rfwi *p, const double *y, float **dest, double *e) {
    int s;
    size_t k;
    double sum = 0.0;
    image_floats(p, y);
    for (s = 0; s < p->shots; ++s) {
        size_t n = p->count[s];
        if (p->b.base.open(p->b.base.state, s, NULL) != 0) return bfail(p, "background preparation", s);
        if (p->b.base.apply_j(p->b.base.state, p->dl, p->dm, dest[s]) != 0) {
            p->b.base.close(p->b.base.state); return bfail(p, "J", s);
        }
        if (p->b.base.close(p->b.base.state) != 0) return bfail(p, "context release", s);
        for (k = 0; k < n; ++k) dest[s][k] = (float)((double)p->dr[s][k] - (double)dest[s][k]);
        if (p->mute) apply_mute(dest[s], n / (2u * (size_t)p->o.lsrtm.nt), p->o.lsrtm.nt, p->pick[s],
                                p->o.lsrtm.dt, p->o.lsrtm.mute_shift, p->o.lsrtm.mute_taper);
        sum += dot_f(dest[s], dest[s], n);
    }
    if (p->b.base.sum(p->b.base.state, &sum, 1) != 0) return rfwi_fail("A-3 global reduction failed");
    *e = 0.5 * sum;
    return 0;
}

static int set_z(struct denise_elastic_psv_rfwi *p, const double *z, double *vp, double *vs) {
    if (denise_elastic_psv_rfwi_model(p, z, p->lam, p->mu, vp, vs) != 0) return -1;
    if (p->b.set_model(p->b.base.state, p->lam, p->mu) != 0)
        return rfwi_fail("A-3 background update failed: %s",
                         p->b.base.error ? p->b.base.error(p->b.base.state) : "backend error");
    return 0;
}

int denise_elastic_psv_rfwi_objective(struct denise_elastic_psv_rfwi *p, const double *z,
                                      const double *y, double *e) {
    if (!p || !z || !y || !e) return rfwi_fail("A-3 objective received a null pointer");
    if (set_z(p, z, NULL, NULL) != 0) return -1;
    return born_pass(p, y, p->work, e);
}

/* s = M J^T W r over all shots (r already weighted once). */
static int normal_pass(struct denise_elastic_psv_rfwi *p, float **r, double *sl, double *sm) {
    int s;
    size_t c;
    memset(sl, 0, p->cells * sizeof(double)); memset(sm, 0, p->cells * sizeof(double));
    for (s = 0; s < p->shots; ++s) {
        size_t n = p->count[s];
        const float *rin = r[s];
        if (p->b.base.open(p->b.base.state, s, NULL) != 0) return bfail(p, "background preparation", s);
        if (p->mute) {
            memcpy(p->tmp, r[s], n * sizeof(float));
            apply_mute(p->tmp, n / (2u * (size_t)p->o.lsrtm.nt), p->o.lsrtm.nt, p->pick[s], p->o.lsrtm.dt,
                       p->o.lsrtm.mute_shift, p->o.lsrtm.mute_taper);
            rin = p->tmp;
        }
        if (p->b.base.apply_jt(p->b.base.state, rin, p->gl, p->gm) != 0) {
            p->b.base.close(p->b.base.state); return bfail(p, "J^T", s);
        }
        if (p->b.base.close(p->b.base.state) != 0) return bfail(p, "context release", s);
        for (c = 0; c < p->cells; ++c) { sl[c] += p->gl[c]; sm[c] += p->gm[c]; }
    }
    for (c = 0; c < p->cells; ++c) { sl[c] *= p->ml[c]; sm[c] *= p->mm[c]; }
    return 0;
}

/* CGLS on y at the current backend model, warm start; r holds W (d_R - J M y)
 * on entry and is advanced recursively. s0 (optional) = M J^T W r on entry.
 * Afterwards e_true is recomputed into work and copied to r. */
static int cgls(struct denise_elastic_psv_rfwi *p, double *y, int steps,
                const double *s0l, const double *s0m, int *done, double *e_true) {
    size_t n2 = 2 * p->cells, c;
    double *pv = NULL, *sv = NULL, gamma = 0.0, sums[2];
    int k, s, status = -1;
    pv = malloc(n2 * sizeof(double)); sv = malloc(n2 * sizeof(double));
    if (!pv || !sv) { free(pv); free(sv); return rfwi_fail("A-3 cannot allocate CGLS vectors"); }
    *done = 0;
    if (s0l) { memcpy(sv, s0l, p->cells * sizeof(double)); memcpy(sv + p->cells, s0m, p->cells * sizeof(double)); }
    else if (normal_pass(p, p->r, sv, sv + p->cells) != 0) goto out;
    for (c = 0; c < n2; ++c) { pv[c] = sv[c]; gamma += sv[c] * sv[c]; }
    if (p->b.base.sum(p->b.base.state, &gamma, 1) != 0) { rfwi_fail("A-3 global reduction failed"); goto out; }
    for (k = 0; k < steps && gamma > 0.0; ++k) {
        double delta, alpha, gnew = 0.0;
        image_floats(p, pv);
        sums[0] = sums[1] = 0.0;
        for (s = 0; s < p->shots; ++s) {
            size_t n = p->count[s];
            if (p->b.base.open(p->b.base.state, s, NULL) != 0) { bfail(p, "background preparation", s); goto out; }
            if (p->b.base.apply_j(p->b.base.state, p->dl, p->dm, p->work[s]) != 0) {
                p->b.base.close(p->b.base.state); bfail(p, "J", s); goto out;
            }
            if (p->b.base.close(p->b.base.state) != 0) { bfail(p, "context release", s); goto out; }
            if (p->mute) apply_mute(p->work[s], n / (2u * (size_t)p->o.lsrtm.nt), p->o.lsrtm.nt, p->pick[s],
                                    p->o.lsrtm.dt, p->o.lsrtm.mute_shift, p->o.lsrtm.mute_taper);
            sums[0] += dot_f(p->work[s], p->work[s], n);
        }
        if (p->b.base.sum(p->b.base.state, sums, 1) != 0) { rfwi_fail("A-3 global reduction failed"); goto out; }
        delta = sums[0];
        if (!(delta > 0.0) || !isfinite(delta)) { rfwi_fail("A-3 ||W J M p||^2 is not positive"); goto out; }
        alpha = gamma / delta;
        for (c = 0; c < n2; ++c) y[c] += alpha * pv[c];
        for (s = 0; s < p->shots; ++s) {
            size_t n = p->count[s], i;
            for (i = 0; i < n; ++i) p->r[s][i] = (float)((double)p->r[s][i] - alpha * (double)p->work[s][i]);
        }
        *done = k + 1;
        if (k + 1 == steps) break;
        if (normal_pass(p, p->r, sv, sv + p->cells) != 0) goto out;
        for (c = 0; c < n2; ++c) gnew += sv[c] * sv[c];
        if (p->b.base.sum(p->b.base.state, &gnew, 1) != 0) { rfwi_fail("A-3 global reduction failed"); goto out; }
        for (c = 0; c < n2; ++c) pv[c] = sv[c] + (gnew / gamma) * pv[c];
        gamma = gnew;
    }
    /* Recomputed (not recursive) objective at the new image. */
    if (born_pass(p, y, p->work, e_true) != 0) goto out;
    status = 0;
out:
    free(pv); free(sv);
    return status;
}

/* Chain dE/dlambda, dE/dmu to the mode parameters (params*cells), masked. */
static void chain(const struct denise_elastic_psv_rfwi *p, const double *vp, const double *vs,
                  const double *gl, const double *gm, double *out) {
    size_t c, n = p->cells;
    for (c = 0; c < n; ++c) {
        double rho = p->o.rho[c], gvp, gvs;
        if (!p->solid[c]) { out[c] = 0.0; if (p->params == 2) out[n + c] = 0.0; continue; }
        gvp = 2.0 * rho * vp[c] * gl[c];
        gvs = 2.0 * rho * vs[c] * (gm[c] - 2.0 * gl[c]);
        if (p->o.mode == DENISE_RFWI_VP_FIXED_RATIO) out[c] = gvp + gvs / p->kappa[c];
        else if (p->o.mode == DENISE_RFWI_VP_ONLY) out[c] = gvp;
        else { out[c] = gvp; out[n + c] = gvs; }
    }
}

int denise_elastic_psv_rfwi_chain(const struct denise_elastic_psv_rfwi *p, const double *z,
                                  const double *g_lambda, const double *g_mu, double *g_z) {
    size_t n;
    int k, status = -1;
    double *vp = NULL, *vs = NULL, *gp = NULL;
    float *l = NULL, *m = NULL;
    if (!p || !z || !g_lambda || !g_mu || !g_z) return rfwi_fail("A-3 chain received a null pointer");
    n = p->cells;
    vp = malloc(n * sizeof(double)); vs = malloc(n * sizeof(double));
    gp = malloc((size_t)p->params * n * sizeof(double));
    l = malloc(n * sizeof(float)); m = malloc(n * sizeof(float));
    if (!vp || !vs || !gp || !l || !m) { rfwi_fail("A-3 chain cannot allocate"); goto out; }
    if (denise_elastic_psv_rfwi_model(p, z, l, m, vp, vs) != 0) goto out;
    chain(p, vp, vs, g_lambda, g_mu, gp);
    for (k = 0; k < p->params; ++k)
        if (denise_elastic_psv_rfwi_smooth(p->o.nx, p->o.ny, p->o.dh, p->o.sigma, 1,
                                           gp + (size_t)k * n, g_z + (size_t)k * n) != 0) goto out;
    status = 0;
out:
    free(vp); free(vs); free(gp); free(l); free(m);
    return status;
}

int denise_elastic_psv_rfwi_gradient(struct denise_elastic_psv_rfwi *p, const double *z,
                                     const double *y, double *e, double *g_z, double *term_as1,
                                     double *term_ats0, double *term_h, double *rho) {
    size_t c, n, i;
    int s, k, status = -1;
    double sum = 0.0, rr = 0.0, *vp = NULL, *vs = NULL, *gl = NULL, *gm = NULL, *gp = NULL;
    struct denise_elastic_psv_born_gradient_terms terms;
    if (!p || !z || !y || !e || !g_z) return rfwi_fail("A-3 gradient received a null pointer");
    n = p->cells;
    vp = malloc(n * sizeof(double)); vs = malloc(n * sizeof(double));
    gl = malloc(n * sizeof(double)); gm = malloc(n * sizeof(double));
    gp = malloc((size_t)p->params * n * sizeof(double));
    if (!vp || !vs || !gl || !gm || !gp) { rfwi_fail("A-3 gradient cannot allocate"); goto out; }
    if (set_z(p, z, vp, vs) != 0) goto out;
    image_floats(p, y);
    for (k = 0; k < 7; ++k) memset(p->acc[k], 0, n * sizeof(double));
    terms.as1_lambda = p->t[0]; terms.as1_mu = p->t[1];
    terms.ats0_lambda = p->t[2]; terms.ats0_mu = p->t[3]; terms.h_mu = p->t[4];
    terms.jt_lambda = p->t[5]; terms.jt_mu = p->t[6];
    for (s = 0; s < p->shots; ++s) {
        size_t m = p->count[s], nrec = m / (2u * (size_t)p->o.lsrtm.nt);
        if (p->b.base.open(p->b.base.state, s, NULL) != 0) { bfail(p, "background preparation", s); goto out; }
        if (p->b.apply_j_retain(p->b.base.state, p->dl, p->dm, p->work[s]) != 0) {
            p->b.base.close(p->b.base.state); bfail(p, "J (retained)", s); goto out;
        }
        /* residual W (J M y - d_R), objective, then W^T of it */
        for (i = 0; i < m; ++i) p->work[s][i] = (float)((double)p->work[s][i] - (double)p->dr[s][i]);
        if (p->mute) apply_mute(p->work[s], nrec, p->o.lsrtm.nt, p->pick[s], p->o.lsrtm.dt,
                                p->o.lsrtm.mute_shift, p->o.lsrtm.mute_taper);
        sum += dot_f(p->work[s], p->work[s], m);
        if (p->mute) apply_mute(p->work[s], nrec, p->o.lsrtm.nt, p->pick[s], p->o.lsrtm.dt,
                                p->o.lsrtm.mute_shift, p->o.lsrtm.mute_taper);
        if (p->b.gradient(p->b.base.state, p->work[s], &terms) != 0) {
            p->b.base.close(p->b.base.state); bfail(p, "background gradient", s); goto out;
        }
        if (p->b.base.close(p->b.base.state) != 0) { bfail(p, "context release", s); goto out; }
        for (k = 0; k < 7; ++k) for (c = 0; c < n; ++c) p->acc[k][c] += p->t[k][c];
    }
    if (p->b.base.sum(p->b.base.state, &sum, 1) != 0) { rfwi_fail("A-3 global reduction failed"); goto out; }
    *e = 0.5 * sum;
    /* rho at the stored image: || M J^T W^T W (J M y - d_R) || / s0_norm */
    for (c = 0; c < n; ++c) {
        double a = p->ml[c] * p->acc[5][c], b = p->mm[c] * p->acc[6][c];
        rr += a * a + b * b;
    }
    if (rho) *rho = p->s0_norm > 0.0 ? sqrt(rr) / p->s0_norm : 0.0;
    for (c = 0; c < n; ++c) { gl[c] = p->acc[0][c] + p->acc[2][c]; gm[c] = p->acc[1][c] + p->acc[3][c] + p->acc[4][c]; }
    chain(p, vp, vs, gl, gm, gp);
    for (k = 0; k < p->params; ++k)
        if (denise_elastic_psv_rfwi_smooth(p->o.nx, p->o.ny, p->o.dh, p->o.sigma, 1,
                                           gp + (size_t)k * n, g_z + (size_t)k * n) != 0) goto out;
    if (term_as1) chain(p, vp, vs, p->acc[0], p->acc[1], term_as1);
    if (term_ats0) chain(p, vp, vs, p->acc[2], p->acc[3], term_ats0);
    if (term_h) { memset(gl, 0, n * sizeof(double)); chain(p, vp, vs, gl, p->acc[4], term_h); }
    status = 0;
out:
    free(vp); free(vs); free(gl); free(gm); free(gp);
    return status;
}

int denise_elastic_psv_rfwi_create(const struct denise_elastic_psv_rfwi_backend *backend,
                                   const float *const *data,
                                   const struct denise_elastic_psv_rfwi_options *o,
                                   struct denise_elastic_psv_rfwi **output) {
    struct denise_elastic_psv_rfwi *p;
    const struct denise_elastic_psv_lsrtm_options *a;
    const struct denise_elastic_psv_lsrtm_backend *b;
    size_t c, n, max_n = 1;
    int s, k, need_common, need_class;
    double *w = NULL, *wl = NULL, *wm = NULL, *sw = NULL, *swl = NULL, *swm = NULL;
    double eps = 0.0, epsl = 0.0, epsm = 0.0, sum[2];
    float *fbuf = NULL;
    rfwi_error[0] = '\0';
    if (!output) return rfwi_fail("A-3 output problem pointer is null");
    *output = NULL;
    if (!backend || !data || !o) return rfwi_fail("A-3 backend, data or options missing");
    b = &backend->base; a = &o->lsrtm;
    if (!b->open || !b->apply_j || !b->apply_jt || !b->close || !b->sum || !b->data_count
        || !b->illuminate || !b->epsilon || !backend->set_model || !backend->apply_j_retain || !backend->gradient)
        return rfwi_fail("A-3 backend incomplete");
    if (o->cycles < 1) return rfwi_fail("A-3 RFWI_ITER (record 164) must be >= 1");
    if (!(o->sigma > 0.0) || !isfinite(o->sigma)) return rfwi_fail("A-3 RFWI_SMOOTH (record 165) must be > 0");
    if (o->mode < 0 || o->mode > 2) return rfwi_fail("A-3 RFWI_PARAM (record 166) must be 0, 1 or 2");
    if (!(o->step > 0.0) || o->step > (double)0.2f) return rfwi_fail("A-3 RFWI_STEP (record 167) must lie in (0, 0.2]");
    if (o->cgls_steps < 1) return rfwi_fail("A-3 RFWI_CGLS (record 168) must be >= 1");
    if (a->iterations < 1) return rfwi_fail("A-3 needs LSRTM_ITER (record 154) >= 1");
    if (a->data_residual != 1) return rfwi_fail("A-3 needs RTM_DATA_RESIDUAL (record 155) = 1 (d_R = d - F(m_start))");
    if (a->precondition < 0 || a->precondition > 2) return rfwi_fail("A-3 LSRTM_PRECOND must be 0, 1 or 2");
    if (a->precondition && (!isfinite(a->kappa) || !(a->kappa > 0.0))) return rfwi_fail("A-3 LSRTM_PRECOND_EPS must be > 0");
    if (a->topmute != 0 && a->topmute != 1) return rfwi_fail("A-3 RTM_TOPMUTE must be 0 or 1");
    if (a->nt < 1 || !(a->dt > 0.0)) return rfwi_fail("A-3 needs NT and DT");
    if (a->window || a->offset_min != 0.0 || a->offset_max != 0.0 || a->offset_taper != 0.0
        || a->shift_slope != 0.0 || a->shift_knee != 0.0 || a->shift_max != 0.0
        || a->control_stride || a->qc_stride)
        return rfwi_fail("A-3 does not use the B4-W window, control shots or QC gathers (records 187-195 must be 0)");
    if (!o->lambda0 || !o->mu0 || !o->rho || o->nx < 1 || o->ny < 1 || !(o->dh > 0.0) || !(o->dt > 0.0))
        return rfwi_fail("A-3 needs the start model, grid, DH and DT");
    if ((size_t)o->nx * (size_t)o->ny != b->cells)
        return rfwi_fail("A-3 v1 is serial: the smoothing grid must be the whole model");
    p = calloc(1, sizeof(*p));
    if (!p) return rfwi_fail("A-3 cannot allocate the problem");
    p->b = *backend; p->o = *o;
    p->cells = n = b->cells; p->shots = b->shot_count;
    p->params = o->mode == DENISE_RFWI_VP_VS ? 2 : 1;
    p->mute = a->topmute;
    p->count = calloc((size_t)p->shots, sizeof(size_t));
    p->dr = calloc((size_t)p->shots, sizeof(float *));
    p->r = calloc((size_t)p->shots, sizeof(float *));
    p->work = calloc((size_t)p->shots, sizeof(float *));
    p->pick = calloc((size_t)p->shots, sizeof(double *));
    if (!p->count || !p->dr || !p->r || !p->work || !p->pick) goto oom;
    for (s = 0; s < p->shots; ++s) {
        p->count[s] = b->data_count(b->state, s);
        if (p->count[s] > max_n) max_n = p->count[s];
        p->dr[s] = malloc((p->count[s] ? p->count[s] : 1) * sizeof(float));
        p->r[s] = malloc((p->count[s] ? p->count[s] : 1) * sizeof(float));
        p->work[s] = malloc((p->count[s] ? p->count[s] : 1) * sizeof(float));
        p->pick[s] = malloc((p->count[s] / (2u * (size_t)a->nt) + 1) * sizeof(double));
        if (!p->dr[s] || !p->r[s] || !p->work[s] || !p->pick[s] || !data[s]) goto oom;
    }
    p->ml = malloc(n * sizeof(double)); p->mm = malloc(n * sizeof(double));
    p->s0l = calloc(n, sizeof(double)); p->s0m = calloc(n, sizeof(double));
    p->vp0 = malloc(n * sizeof(double)); p->vs0 = malloc(n * sizeof(double));
    p->kappa = malloc(n * sizeof(double)); p->solid = malloc(n);
    p->lam = malloc(n * sizeof(float)); p->mu = malloc(n * sizeof(float));
    p->dl = malloc(n * sizeof(float)); p->dm = malloc(n * sizeof(float));
    p->tmp = malloc(max_n * sizeof(float));
    p->gl = malloc(n * sizeof(double)); p->gm = malloc(n * sizeof(double));
    fbuf = malloc(max_n * sizeof(float));
    for (k = 0; k < 7; ++k) { p->t[k] = malloc(n * sizeof(double)); p->acc[k] = malloc(n * sizeof(double)); if (!p->t[k] || !p->acc[k]) goto oom; }
    if (!p->ml || !p->mm || !p->s0l || !p->s0m || !p->vp0 || !p->vs0 || !p->kappa || !p->solid
        || !p->lam || !p->mu || !p->dl || !p->dm || !p->tmp || !p->gl || !p->gm || !fbuf) goto oom;
    for (c = 0; c < n; ++c) {
        double rho = o->rho[c];
        p->solid[c] = o->mu0[c] > 0.0f;
        p->vs0[c] = sqrt((double)o->mu0[c] / rho);
        p->vp0[c] = sqrt(((double)o->lambda0[c] + 2.0 * (double)o->mu0[c]) / rho);
        p->kappa[c] = p->solid[c] ? p->vp0[c] / p->vs0[c] : 0.0;
    }
    /* Pass 0 at m_start: d_R, mute picks, maps, J^T W^2 d_R. */
    need_common = a->precondition == 1;
    need_class = a->precondition == 2;
    if (need_common) { w = calloc(n, sizeof(double)); sw = malloc(n * sizeof(double)); if (!w || !sw) goto oom; }
    if (need_class) {
        wl = calloc(n, sizeof(double)); wm = calloc(n, sizeof(double));
        swl = malloc(n * sizeof(double)); swm = malloc(n * sizeof(double));
        if (!wl || !wm || !swl || !swm) goto oom;
    }
    if (backend->set_model(b->state, o->lambda0, o->mu0) != 0) { bfail(p, "start model", 0); goto fail; }
    for (s = 0; s < p->shots; ++s) {
        size_t m = p->count[s], i, nrec = m / (2u * (size_t)a->nt);
        if (b->open(b->state, s, fbuf) != 0) { bfail(p, "background preparation", s); goto fail; }
        for (i = 0; i < m; ++i) p->dr[s][i] = data[s][i] - fbuf[i];
        memcpy(p->r[s], p->dr[s], m * sizeof(float));
        memcpy(p->tmp, p->dr[s], m * sizeof(float));
        if (p->mute) {
            mute_picks(fbuf, nrec, a->nt, a->mute_threshold, a->dt, p->pick[s]);
            apply_mute(p->r[s], nrec, a->nt, p->pick[s], a->dt, a->mute_shift, a->mute_taper);   /* W d_R */
            memcpy(p->tmp, p->r[s], m * sizeof(float));
            apply_mute(p->tmp, nrec, a->nt, p->pick[s], a->dt, a->mute_shift, a->mute_taper);    /* W^2 d_R */
        }
        if (b->apply_jt(b->state, p->tmp, p->gl, p->gm) != 0) { b->close(b->state); bfail(p, "J^T", s); goto fail; }
        for (c = 0; c < n; ++c) { p->s0l[c] += p->gl[c]; p->s0m[c] += p->gm[c]; }
        if (need_common || need_class) {
            if (b->illuminate(b->state, need_common ? sw : NULL, need_class ? swl : NULL,
                              need_class ? swm : NULL) != 0) { b->close(b->state); bfail(p, "illumination walk", s); goto fail; }
            for (c = 0; c < n; ++c) {
                if (need_common) w[c] += sw[c];
                if (need_class) { wl[c] += swl[c]; wm[c] += swm[c]; }
            }
        }
        if (b->close(b->state) != 0) { bfail(p, "context release", s); goto fail; }
    }
    if (need_common && b->epsilon(b->state, w, a->kappa, &eps) != 0) { rfwi_fail("A-3 epsilon failed"); goto fail; }
    if (need_class && (b->epsilon(b->state, wl, a->kappa, &epsl) != 0 || b->epsilon(b->state, wm, a->kappa, &epsm) != 0)) {
        rfwi_fail("A-3 epsilon failed"); goto fail;
    }
    for (c = 0; c < n; ++c) {
        double base = a->taper ? a->taper[c] : 1.0;
        if (need_common) { p->ml[c] = base / sqrt(w[c] + eps); p->mm[c] = p->ml[c]; }
        else if (need_class) { p->ml[c] = base / sqrt(wl[c] + epsl); p->mm[c] = base / sqrt(wm[c] + epsm); }
        else { p->ml[c] = base; p->mm[c] = base; }
        if (o->mu0[c] == 0.0f) p->mm[c] = 0.0;
        p->s0l[c] *= p->ml[c]; p->s0m[c] *= p->mm[c];
    }
    sum[0] = sum[1] = 0.0;
    for (c = 0; c < n; ++c) sum[0] += p->s0l[c] * p->s0l[c] + p->s0m[c] * p->s0m[c];
    for (s = 0; s < p->shots; ++s) sum[1] += dot_f(p->r[s], p->r[s], p->count[s]);
    if (b->sum(b->state, sum, 2) != 0) { rfwi_fail("A-3 global reduction failed"); goto fail; }
    p->s0_norm = sqrt(sum[0]);
    p->e_initial = 0.5 * sum[1];
    if (!(p->s0_norm > 0.0)) { rfwi_fail("A-3 preconditioned gradient is zero; nothing to invert"); goto fail; }
    free(w); free(wl); free(wm); free(sw); free(swl); free(swm); free(fbuf);
    *output = p;
    return 0;
oom:
    rfwi_fail("A-3 cannot allocate the problem buffers");
fail:
    free(w); free(wl); free(wm); free(sw); free(swl); free(swm); free(fbuf);
    p->release = NULL;
    denise_elastic_psv_rfwi_destroy(&p);
    return -1;
}

static double norm2(const double *a, size_t n) {
    double s = 0.0;
    size_t i;
    for (i = 0; i < n; ++i) s += a[i] * a[i];
    return sqrt(s);
}

int denise_elastic_psv_rfwi_run(struct denise_elastic_psv_rfwi *p,
                                denise_elastic_psv_rfwi_callback callback, void *user,
                                struct denise_elastic_psv_rfwi_result *res) {
    size_t n, nz, c;
    double *z = NULL, *zt = NULL, *y = NULL, *yt = NULL, *g = NULL, *u = NULL, *us = NULL;
    double *ta = NULL, *tb = NULL, *th = NULL, *vp = NULL, *vs = NULL, *bl = NULL, *bm = NULL;
    float **swap;
    int k, done, status = -1, failed_checks = 0, accepted_total = 0, n_eff;
    double e_base, e_new;
    struct denise_elastic_psv_rfwi_cycle info;
    if (!p || !res) return rfwi_fail("A-3 run received a null pointer");
    memset(res, 0, sizeof(*res));
    n = p->cells; nz = (size_t)p->params * n;
    z = calloc(nz, sizeof(double)); zt = malloc(nz * sizeof(double)); g = malloc(nz * sizeof(double));
    y = calloc(2 * n, sizeof(double)); yt = malloc(2 * n * sizeof(double));
    u = malloc(n * sizeof(double)); us = malloc(n * sizeof(double));
    ta = malloc(nz * sizeof(double)); tb = malloc(nz * sizeof(double)); th = malloc(nz * sizeof(double));
    vp = malloc(n * sizeof(double)); vs = malloc(n * sizeof(double));
    bl = malloc(n * sizeof(double)); bm = malloc(n * sizeof(double));
    if (!z || !zt || !g || !y || !yt || !u || !us || !ta || !tb || !th || !vp || !vs || !bl || !bm) {
        rfwi_fail("A-3 run cannot allocate"); goto out;
    }
    res->e_initial = p->e_initial; res->s0_norm = p->s0_norm;
    /* Cycle 1 (a): A-2 CGLS from y = 0 at m_start; r = W d_R from pass 0. */
    if (set_z(p, z, vp, vs) != 0) goto out;
    memset(&info, 0, sizeof(info));
    info.e_a0 = p->e_initial;
    if (cgls(p, y, p->o.lsrtm.iterations, p->s0l, p->s0m, &done, &e_new) != 0) goto out;
    swap = p->r; p->r = p->work; p->work = swap;   /* r = recomputed residual */
    info.image_accepted = e_new <= info.e_a0;
    if (!info.image_accepted) { rfwi_fail("A-3 initial LSRTM raised E (%.17g > %.17g)", e_new, info.e_a0); goto out; }
    info.e_a1 = e_new;
    n_eff = done;
    for (k = 1; k <= p->o.cycles; ++k) {
        double gtp, alpha, scale = 0.0, rho = 0.0;
        int trials, accepted = 0;
        info.cycle = k;
        e_base = info.e_a1;
        /* (b) partial gradient at fixed y */
        if (denise_elastic_psv_rfwi_gradient(p, z, y, &e_new, g, ta, tb, th, &rho) != 0) goto out;
        info.rho = rho;
        info.norm_as1 = norm2(ta, nz); info.norm_ats0 = norm2(tb, nz); info.norm_h = norm2(th, nz);
        info.norm_gz = norm2(g, nz);
        gtp = -info.norm_gz * info.norm_gz;
        /* step scale: max relative velocity change per unit alpha along p = -g */
        if (denise_elastic_psv_rfwi_smooth(p->o.nx, p->o.ny, p->o.dh, p->o.sigma, 0, g, u) != 0) goto out;
        if (p->params == 2 && denise_elastic_psv_rfwi_smooth(p->o.nx, p->o.ny, p->o.dh, p->o.sigma, 0, g + n, us) != 0) goto out;
        for (c = 0; c < n; ++c) {
            double dv;
            if (!p->solid[c]) continue;
            dv = fabs(u[c]) / p->vp0[c];
            if (dv > scale) scale = dv;
            if (p->params == 2 && fabs(us[c]) / p->vs0[c] > scale) scale = fabs(us[c]) / p->vs0[c];
        }
        info.alpha = 0.0; info.trials = 0; info.max_dv = 0.0; info.background_accepted = 0;
        info.e_c = e_base;
        if (scale > 0.0 && gtp < 0.0) {
            alpha = p->o.step / scale;
            for (trials = 1; trials <= 5; ++trials, alpha *= 0.5) {
                double e_trial;
                for (c = 0; c < nz; ++c) zt[c] = z[c] - alpha * g[c];
                info.trials = trials;
                if (denise_elastic_psv_rfwi_model(p, zt, p->lam, p->mu, vp, vs) != 0) goto out;
                if (!model_admissible(p, vp, vs, p->lam, p->mu)) continue;
                if (p->b.set_model(p->b.base.state, p->lam, p->mu) != 0) { rfwi_fail("A-3 background update failed"); goto out; }
                if (born_pass(p, y, p->work, &e_trial) != 0) goto out;
                if (e_trial <= e_base + 1.0e-4 * alpha * gtp) {
                    accepted = 1; info.alpha = alpha; info.max_dv = alpha * scale; info.e_c = e_trial;
                    memcpy(z, zt, nz * sizeof(double));
                    swap = p->r; p->r = p->work; p->work = swap;  /* r = W (d_R - J(z_new) M y) */
                    break;
                }
            }
        }
        info.background_accepted = accepted;
        if (!accepted) {
            info.e_d = info.e_c; info.check_passed = 0;  /* no check run; image of (a) kept */
            res->stop_reason = DENISE_RFWI_STOP_NO_STEP;
        } else {
            ++accepted_total;
            /* (d) image continuation at the accepted model (= (a) of the next cycle) */
            memcpy(yt, y, 2 * n * sizeof(double));
            if (set_z(p, z, vp, vs) != 0) goto out;
            /* r = W (d_R - J(z_new) M y_old) from the accepted trial; CGLS
             * advances r recursively and leaves the recomputed residual in work. */
            if (cgls(p, yt, p->o.cgls_steps, NULL, NULL, &done, &e_new) != 0) goto out;
            info.check_passed = e_new <= info.e_c;
            if (info.check_passed) {
                memcpy(y, yt, 2 * n * sizeof(double));
                swap = p->r; p->r = p->work; p->work = swap;  /* r = recomputed residual at (z, y_new) */
                n_eff += done; info.e_d = e_new; failed_checks = 0;
            } else {
                /* keep y; rebuild r = W (d_R - J M y) at z */
                if (born_pass(p, y, p->r, &e_base) != 0) goto out;
                info.e_d = info.e_c; ++failed_checks;
            }
        }
        info.accepted_total = accepted_total; info.n_eff = n_eff;
        if (denise_elastic_psv_rfwi_model(p, z, p->lam, p->mu, vp, vs) != 0) goto out;
        for (c = 0; c < n; ++c) { bl[c] = p->ml[c] * y[c]; bm[c] = p->mm[c] * y[n + c]; }
        info.params = p->params; info.lambda = p->lam; info.mu = p->mu; info.vp = vp; info.vs = vs;
        info.image_lambda = bl; info.image_mu = bm; info.grad_z = g;
        info.term_as1 = ta; info.term_ats0 = tb; info.term_h = th;
        res->cycles_done = k;
        if (callback && callback(user, &info) != 0) { rfwi_fail("A-3 cycle output failed"); goto out; }
        if (!accepted) break;
        if (failed_checks >= 2) { res->stop_reason = DENISE_RFWI_STOP_CHECK; break; }
        /* next cycle: (a) is this (d) */
        info.e_a0 = info.e_c; info.e_a1 = info.e_d; info.image_accepted = info.check_passed;
        if (k == p->o.cycles) res->stop_reason = DENISE_RFWI_STOP_CYCLES;
    }
    status = 0;
out:
    free(z); free(zt); free(g); free(y); free(yt); free(u); free(us);
    free(ta); free(tb); free(th); free(vp); free(vs); free(bl); free(bm);
    return status;
}

/* ------------------------------------------------------------------ */
/* Serial CPU backend                                                   */
/* ------------------------------------------------------------------ */
struct serial_state {
    struct denise_elastic_psv_migration_request request;
    struct denise_elastic_psv_born *context;
    float *lambda, *mu;
    size_t trajectory_bytes, cells;
    int segments, epsilon_failed;
};

static size_t serial_data_count(void *state, int shot) {
    struct serial_state *b = state;
    return (size_t)b->request.nt * (size_t)b->request.shots[shot].receiver_count * 2u;
}

static int serial_open(void *state, int shot, float *background) {
    struct serial_state *b = state;
    const struct denise_elastic_psv_migration_request *q = &b->request;
    const struct denise_elastic_psv_migration_shot *s = &q->shots[shot];
    struct denise_elastic_psv_born_config c;
    size_t estimate;
    int status;
    memset(&c, 0, sizeof(c));
    c.nx = q->nx; c.ny = q->ny; c.nt = q->nt; c.fw = q->fw; c.dh = q->dh; c.dt = q->dt;
    c.l = q->l; c.invmat1 = q->invmat1; c.fdorder = q->fdorder; c.ndt = q->ndt;
    c.dtinv = q->dtinv; c.free_surface = q->free_surface; c.boundary = q->boundary;
    c.mpi_size = q->mpi_size; c.receiver_components = q->receiver_components;
    c.lambda = b->lambda; c.mu = b->mu; c.rho = q->rho;
    c.source_i = s->source_i; c.source_j = s->source_j; c.source_samples = s->source_samples;
    c.receiver_count = s->receiver_count; c.receiver_i = s->receiver_i; c.receiver_j = s->receiver_j;
    c.cpml_enabled = q->cpml_enabled; c.pml_reflection = q->pml_reflection;
    c.pml_power = q->pml_power; c.pml_kmax = q->pml_kmax; c.pml_fpml = q->pml_fpml;
    c.pml_damping_speed = q->pml_damping_speed;
    if (denise_elastic_psv_born_create(&c, &b->context) != 0) return -1;
    status = denise_elastic_psv_born_estimate_replay_storage(b->context, b->segments, &estimate);
    if (status == 0 && estimate && estimate < b->trajectory_bytes
        && denise_elastic_psv_born_set_replay_segments(b->context, b->segments) != 0) return -1;
    if (status != 0 || !estimate) return -1;
    return denise_elastic_psv_born_prepare(b->context, background);
}

static int serial_apply_j(void *state, const float *dl, const float *dm, float *data) {
    return denise_elastic_psv_born_apply_j(((struct serial_state *)state)->context, dl, dm, data);
}
static int serial_apply_jt(void *state, const float *data, double *gl, double *gm) {
    return denise_elastic_psv_born_apply_jt(((struct serial_state *)state)->context, data, gl, gm);
}
static int serial_retain(void *state, const float *dl, const float *dm, float *data) {
    return denise_elastic_psv_born_apply_j_retain(((struct serial_state *)state)->context, dl, dm, data);
}
static int serial_gradient(void *state, const float *residual,
                           const struct denise_elastic_psv_born_gradient_terms *t) {
    return denise_elastic_psv_born_background_gradient(((struct serial_state *)state)->context, residual, t);
}
static int serial_illuminate(void *state, double *w, double *wl, double *wm) {
    struct serial_state *b = state;
    struct denise_elastic_psv_illumination_maps maps;
    maps.w = w; maps.wl = wl; maps.wm = wm; maps.cells = b->cells;
    if (w) memset(w, 0, b->cells * sizeof(double));
    if (wl) memset(wl, 0, b->cells * sizeof(double));
    if (wm) memset(wm, 0, b->cells * sizeof(double));
    return denise_elastic_psv_born_visit_background(b->context, denise_elastic_psv_illumination_maps_visitor, &maps);
}
static int serial_close(void *state) {
    denise_elastic_psv_born_destroy(&((struct serial_state *)state)->context);
    return 0;
}
static int serial_sum(void *state, double *values, int count) {
    (void)state; (void)values; (void)count;
    return 0;
}
static int serial_epsilon(void *state, const double *w, double kappa, double *eps) {
    struct serial_state *b = state;
    int status = denise_elastic_psv_illumination_epsilon(w, b->cells, kappa, eps);
    b->epsilon_failed = status != 0;
    return status;
}
static const char *serial_error(void *state) {
    struct serial_state *b = state;
    return b->epsilon_failed ? denise_elastic_psv_image_conditioning_last_error()
                             : denise_elastic_psv_born_last_error();
}
static int serial_set_model(void *state, const float *lambda, const float *mu) {
    struct serial_state *b = state;
    memcpy(b->lambda, lambda, b->cells * sizeof(float));
    memcpy(b->mu, mu, b->cells * sizeof(float));
    return 0;
}
static void serial_release(void *state) {
    struct serial_state *b = state;
    if (!b) return;
    denise_elastic_psv_born_destroy(&b->context);
    free(b->lambda); free(b->mu); free(b);
}

int denise_elastic_psv_rfwi_serial_problem(const struct denise_elastic_psv_migration_request *request,
                                           const struct denise_elastic_psv_rfwi_options *options,
                                           struct denise_elastic_psv_rfwi **problem) {
    struct serial_state *state;
    struct denise_elastic_psv_rfwi_backend backend;
    const float **data;
    size_t cells = 0;
    int s, status;
    if (!problem) return rfwi_fail("A-3 output problem pointer is null");
    *problem = NULL;
    if (!request || !options) return rfwi_fail("A-3 request or options missing");
    if (request->free_surface) return rfwi_fail("A-3 v1 does not yet support FREE_SURF");
    state = calloc(1, sizeof(*state));
    if (!state) return rfwi_fail("A-3 cannot allocate the backend");
    if (denise_elastic_psv_migration_validate(request, &cells, &state->trajectory_bytes) != 0) {
        free(state); return rfwi_fail("A-3 request: %s", denise_elastic_psv_migration_last_error());
    }
    state->request = *request; state->cells = cells;
    state->segments = request->nt < 32 ? request->nt : 32;
    state->lambda = malloc(cells * sizeof(float)); state->mu = malloc(cells * sizeof(float));
    data = malloc((size_t)request->shot_count * sizeof(*data));
    if (!state->lambda || !state->mu || !data) { free(data); serial_release(state); return rfwi_fail("A-3 cannot allocate the backend"); }
    memcpy(state->lambda, request->lambda, cells * sizeof(float));
    memcpy(state->mu, request->mu, cells * sizeof(float));
    for (s = 0; s < request->shot_count; ++s) data[s] = request->shots[s].migration_data;
    memset(&backend, 0, sizeof(backend));
    backend.base.state = state; backend.base.cells = cells; backend.base.shot_count = request->shot_count;
    backend.base.data_count = serial_data_count; backend.base.open = serial_open;
    backend.base.apply_j = serial_apply_j; backend.base.apply_jt = serial_apply_jt;
    backend.base.illuminate = serial_illuminate; backend.base.close = serial_close;
    backend.base.sum = serial_sum; backend.base.epsilon = serial_epsilon; backend.base.error = serial_error;
    backend.set_model = serial_set_model; backend.apply_j_retain = serial_retain; backend.gradient = serial_gradient;
    status = denise_elastic_psv_rfwi_create(&backend, data, options, problem);
    free(data);
    if (status != 0) { serial_release(state); return -1; }
    (*problem)->release = serial_release;
    return 0;
}

int denise_elastic_psv_rfwi_serial(const struct denise_elastic_psv_migration_request *request,
                                   const struct denise_elastic_psv_rfwi_options *options,
                                   denise_elastic_psv_rfwi_callback callback, void *user,
                                   struct denise_elastic_psv_rfwi_result *result) {
    struct denise_elastic_psv_rfwi *problem = NULL;
    int status;
    if (denise_elastic_psv_rfwi_serial_problem(request, options, &problem) != 0) return -1;
    status = denise_elastic_psv_rfwi_run(problem, callback, user, result);
    denise_elastic_psv_rfwi_destroy(&problem);
    return status;
}
