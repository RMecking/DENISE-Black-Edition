/* A-2 elastic P/SV LSRTM: generic CGLS over the M9 Born operator interface,
 * receiver taper and the serial CPU backend. See docs/abb_a2_lsrtm.md.
 * The operator (J, J^T, background) is reached only through the backend. */
#include "denise_elastic_psv_lsrtm.h"
#include "denise_elastic_psv_born.h"
#include "denise_elastic_psv_image_conditioning.h"
#include "elastic_psv_illumination_accumulate.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char lsrtm_error[640];

static int lsrtm_fail(const char *format, ...) {
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(lsrtm_error, sizeof(lsrtm_error), format, arguments);
    va_end(arguments);
    return -1;
}

const char *denise_elastic_psv_lsrtm_last_error(void) {
    return lsrtm_error[0] ? lsrtm_error : "no A-2 LSRTM error";
}

void denise_elastic_psv_lsrtm_result_destroy(struct denise_elastic_psv_lsrtm_result *r) {
    if (!r) return;
    free(r->image_lambda_raw); free(r->image_mu_raw);
    free(r->w_common); free(r->w_lambda); free(r->w_mu);
    free(r->iterate_lambda); free(r->iterate_mu);
    free(r->misfit); free(r->adjoint_relative);
    free(r->control_misfit);
    if (r->qc_weight || r->qc_background || r->qc_born) {
        int k;
        for (k = 0; k < r->qc_count; ++k) {
            if (r->qc_weight) free(r->qc_weight[k]);
            if (r->qc_background) free(r->qc_background[k]);
            if (r->qc_born) free(r->qc_born[k]);
        }
    }
    free(r->qc_shot); free(r->qc_weight); free(r->qc_background); free(r->qc_born);
    memset(r, 0, sizeof(*r));
}

int denise_elastic_psv_receiver_taper(
        int nx, int ny, double dh, int nrec, const int *ri, const int *rj,
        double radius, double floor_value, double *taper) {
    int i, j, k;
    const double pi = 3.14159265358979323846;
    if (nx < 1 || ny < 1 || nrec < 1 || !ri || !rj || !taper)
        return lsrtm_fail("A-2 receiver taper needs a grid, receivers and an output");
    if (!isfinite(dh) || !(dh > 0.0) || !isfinite(radius) || !(radius >= dh))
        return lsrtm_fail("A-2 LSRTM_RECTAPER_RADIUS must be finite and at least DH");
    if (!isfinite(floor_value) || floor_value < 0.0 || !(floor_value < 1.0))
        return lsrtm_fail("A-2 LSRTM_RECTAPER_FLOOR must lie in [0, 1)");
    for (j = 0; j < ny; ++j)
        for (i = 0; i < nx; ++i) {
            double t = 1.0;
            for (k = 0; k < nrec; ++k) {
                double di = (double)(i - ri[k]), dj = (double)(j - rj[k]);
                double r = dh * sqrt(di * di + dj * dj), s, tk;
                if (r >= radius) continue;
                s = sin(pi * r / (2.0 * radius));
                tk = floor_value + (1.0 - floor_value) * (s * s);
                if (tk < t) t = tk;
            }
            taper[(size_t)j * (size_t)nx + (size_t)i] = t;
        }
    return 0;
}

static int backend_fail(const struct denise_elastic_psv_lsrtm_backend *b,
                        const char *what, int shot) {
    return lsrtm_fail("A-2 %s failed for shot %d: %s", what, shot + 1,
                      b->error ? b->error(b->state) : "backend error");
}

/* Collective agreement on a local failure (all ranks leave together). */
static int agree_failure(const struct denise_elastic_psv_lsrtm_backend *b, int bad) {
    double flag = bad ? 1.0 : 0.0;
    if (b->sum(b->state, &flag, 1) != 0) return 1;
    return flag != 0.0;
}

/* Top mute: first arrival per local trace from the background data
 * ([t][r][vx,vy]); t_k = (k + 1) dt; pick = first t_k with
 * |F_vx| + |F_vy| >= a * max over the trace. */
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

/* W(t) = 0 before pick + shift, sin^2 ramp over taper, then 1. */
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

/* B4-W offset band: 1 on [min, max], cos^2 ramps of length L outside;
 * L = 0 gives the half-open band [min, max) so offset classes partition. */
static double window_band(double h, const struct denise_elastic_psv_lsrtm_options *o) {
    const double pi = 3.14159265358979323846;
    double a = fabs(h), L = o->offset_taper, u;
    if (a < o->offset_min) {
        if (!(L > 0.0) || a <= o->offset_min - L) return 0.0;
        u = cos(pi * (o->offset_min - a) / (2.0 * L));
        return u * u;
    }
    if (o->offset_max > 0.0 && (L > 0.0 ? a > o->offset_max : a >= o->offset_max)) {
        if (!(L > 0.0) || a >= o->offset_max + L) return 0.0;
        u = cos(pi * (a - o->offset_max) / (2.0 * L));
        return u * u;
    }
    return 1.0;
}

/* B4-W mute shift growing with offset beyond the knee, optionally capped. */
static double window_shift(double h, const struct denise_elastic_psv_lsrtm_options *o) {
    double a = fabs(h), s = o->mute_shift;
    if (o->shift_slope > 0.0 && a > o->shift_knee) s += o->shift_slope * (a - o->shift_knee);
    if (o->shift_max > 0.0 && s > o->shift_max) s = o->shift_max;
    return s;
}

/* The data weight: the plain top mute (window off, unchanged arithmetic)
 * or the B4-W window. */
static void apply_weight(float *buf, size_t nrec, const double *pick, const double *offset,
                         const struct denise_elastic_psv_lsrtm_options *o) {
    size_t r;
    int k;
    if (!o->window) { apply_mute(buf, nrec, o->nt, pick, o->dt, o->mute_shift, o->mute_taper); return; }
    for (k = 0; k < o->nt; ++k)
        for (r = 0; r < nrec; ++r) {
            double w = mute_weight((double)(k + 1) * o->dt, pick[r], window_shift(offset[r], o), o->mute_taper)
                       * window_band(offset[r], o);
            size_t i = ((size_t)k * nrec + r) * 2;
            buf[i] = (float)((double)buf[i] * w);
            buf[i + 1] = (float)((double)buf[i + 1] * w);
        }
}

static int is_control(const struct denise_elastic_psv_lsrtm_options *o, int s) {
    return o->control_stride > 0 && (s + 1) % o->control_stride == o->control_stride / 2;
}

static int is_qc(const struct denise_elastic_psv_lsrtm_options *o, int s) {
    return o->qc_stride > 0 && (s + 1) % o->qc_stride == 0;
}

static double local_dot_f(const float *a, const float *b, size_t n) {
    double s = 0.0;
    size_t i;
    for (i = 0; i < n; ++i) s += (double)a[i] * (double)b[i];
    return s;
}

int denise_elastic_psv_lsrtm_run(
        const struct denise_elastic_psv_lsrtm_backend *b,
        const float *const *data,
        const struct denise_elastic_psv_lsrtm_options *o,
        struct denise_elastic_psv_lsrtm_result *res) {
    size_t cells, p, n, max_n = 0;
    int s, k, N, need_common, need_class, status = -1;
    double *gl = NULL, *gm = NULL, *sw = NULL, *swl = NULL, *swm = NULL;
    double *ml = NULL, *mm = NULL, *pl = NULL, *pm = NULL, *sl = NULL, *sm = NULL;
    double *yl = NULL, *ym = NULL;
    float *fbuf = NULL, *tmp = NULL, *dl = NULL, *dm = NULL;
    float **r = NULL, **q = NULL;
    double **pick = NULL, **offset = NULL;
    int mute = o ? o->topmute : 0, need_f, control = 0, qc = 0;
    double gamma = 0.0, sums[3];
    lsrtm_error[0] = '\0';
    if (!res) return lsrtm_fail("A-2 LSRTM result is null");
    memset(res, 0, sizeof(*res));
    if (!b || !data || !o || !b->open || !b->apply_j || !b->apply_jt || !b->close
        || !b->sum || !b->data_count || !b->illuminate || !b->epsilon)
        return lsrtm_fail("A-2 LSRTM backend or arguments incomplete");
    cells = b->cells;
    N = o->iterations;
    if (!cells || b->shot_count < 1) return lsrtm_fail("A-2 LSRTM needs cells and shots");
    if (N < 0) return lsrtm_fail("A-2 LSRTM_ITER must be >= 0");
    if (o->data_residual != 0 && o->data_residual != 1)
        return lsrtm_fail("A-2 RTM_DATA_RESIDUAL must be 0 or 1");
    if (o->precondition < 0 || o->precondition > 2)
        return lsrtm_fail("A-2 LSRTM_PRECOND must be 0, 1 or 2");
    if (o->precondition && (!isfinite(o->kappa) || !(o->kappa > 0.0)))
        return lsrtm_fail("A-2 LSRTM_PRECOND_EPS must be finite and positive with LSRTM_PRECOND");
    if (N > 0 && !o->mu) return lsrtm_fail("A-2 LSRTM needs the background mu for the fluid mask");
    if (o->topmute != 0 && o->topmute != 1) return lsrtm_fail("A-2 RTM_TOPMUTE must be 0 or 1");
    if (mute && (!isfinite(o->mute_threshold) || !(o->mute_threshold > 0.0) || !(o->mute_threshold < 1.0)
                 || !isfinite(o->mute_shift) || o->mute_shift < 0.0 || !isfinite(o->mute_taper)
                 || o->mute_taper < 0.0 || o->nt < 1 || !isfinite(o->dt) || !(o->dt > 0.0)))
        return lsrtm_fail("A-2 top mute needs 0 < a < 1, shift >= 0, taper >= 0, NT >= 1 and DT > 0");
    if (o->window != 0 && o->window != 1) return lsrtm_fail("B4-W RTM_WINDOW must be 0 or 1");
    if (o->window && (!mute || !b->trace_offsets))
        return lsrtm_fail("B4-W window needs the top mute (RTM_TOPMUTE = 1) and trace offsets");
    if (o->window && (!isfinite(o->offset_min) || o->offset_min < 0.0 || !isfinite(o->offset_max)
                      || (o->offset_max != 0.0 && !(o->offset_max > o->offset_min))
                      || !isfinite(o->offset_taper) || o->offset_taper < 0.0
                      || !isfinite(o->shift_slope) || o->shift_slope < 0.0
                      || !isfinite(o->shift_knee) || o->shift_knee < 0.0
                      || !isfinite(o->shift_max) || (o->shift_max != 0.0 && !(o->shift_max >= o->mute_shift))))
        return lsrtm_fail("B4-W window needs offset_min >= 0, offset_max 0 or > offset_min, offset_taper >= 0, "
                          "shift_slope >= 0, shift_knee >= 0 and shift_max 0 or >= the mute shift");
    if (!o->window && (o->offset_min != 0.0 || o->offset_max != 0.0 || o->offset_taper != 0.0
                       || o->shift_slope != 0.0 || o->shift_knee != 0.0 || o->shift_max != 0.0))
        return lsrtm_fail("B4-W window settings must be 0 without RTM_WINDOW");
    if (o->control_stride != 0 && (o->control_stride < 2 || N < 1))
        return lsrtm_fail("B4-W LSRTM_CONTROL_STRIDE must be 0 or >= 2, and needs LSRTM_ITER > 0");
    if (o->qc_stride < 0 || (o->qc_stride > 0 && N < 1))
        return lsrtm_fail("B4-W RTM_QC_STRIDE must be 0 or >= 1, and needs LSRTM_ITER > 0");
    for (s = 0; s < b->shot_count; ++s) {
        if (is_control(o, s)) ++control;
        if (is_qc(o, s)) ++qc;
    }
    need_f = o->data_residual || mute || qc > 0;
    need_common = o->want_common_map || (N > 0 && o->precondition == 1);
    need_class = N > 0 && o->precondition == 2;
    res->cells = cells;
    for (s = 0; s < b->shot_count; ++s) {
        n = b->data_count(b->state, s);   /* 0 on an MPI rank without receivers */
        if (!data[s]) return lsrtm_fail("A-2 shot %d has no data", s + 1);
        if (n > max_n) max_n = n;
    }
    res->image_lambda_raw = calloc(cells, sizeof(double));
    res->image_mu_raw = calloc(cells, sizeof(double));
    gl = malloc(cells * sizeof(double));
    gm = malloc(cells * sizeof(double));
    if (!max_n) max_n = 1;
    if (need_f) fbuf = malloc(max_n * sizeof(float));
    tmp = malloc(max_n * sizeof(float));
    if (agree_failure(b, !res->image_lambda_raw || !res->image_mu_raw || !gl || !gm || !tmp
        || (need_f && !fbuf))) { lsrtm_fail("A-2 cannot allocate image buffers"); goto done; }
    if (mute) {
        int bad = 0;
        pick = calloc((size_t)b->shot_count, sizeof(double *));
        if (!pick) bad = 1;
        for (s = 0; !bad && s < b->shot_count; ++s) {
            size_t nrec = b->data_count(b->state, s) / (2u * (size_t)o->nt);
            pick[s] = malloc((nrec ? nrec : 1) * sizeof(double));
            if (!pick[s]) bad = 1;
        }
        if (agree_failure(b, bad)) { lsrtm_fail("A-2 cannot allocate mute picks"); goto done; }
    }
    if (o->window) {
        int bad = 0;
        offset = calloc((size_t)b->shot_count, sizeof(double *));
        if (!offset) bad = 1;
        for (s = 0; !bad && s < b->shot_count; ++s) {
            size_t nrec = b->data_count(b->state, s) / (2u * (size_t)o->nt);
            offset[s] = malloc((nrec ? nrec : 1) * sizeof(double));
            if (!offset[s] || b->trace_offsets(b->state, s, offset[s]) != 0) bad = 1;
        }
        if (agree_failure(b, bad)) { lsrtm_fail("B4-W cannot set up the trace offsets"); goto done; }
    }
    res->control_shots = control;
    if (control) {
        res->control_misfit = calloc((size_t)N + 1, sizeof(double));
        if (agree_failure(b, !res->control_misfit)) { lsrtm_fail("B4-W cannot allocate the control misfit"); goto done; }
    }
    if (qc) {
        int bad = 0, i = 0;
        res->qc_count = qc;
        res->qc_shot = calloc((size_t)qc, sizeof(int));
        res->qc_weight = calloc((size_t)qc, sizeof(float *));
        res->qc_background = calloc((size_t)qc, sizeof(float *));
        res->qc_born = calloc((size_t)qc, sizeof(float *));
        if (!res->qc_shot || !res->qc_weight || !res->qc_background || !res->qc_born) bad = 1;
        for (s = 0; !bad && s < b->shot_count; ++s) {
            if (!is_qc(o, s)) continue;
            n = b->data_count(b->state, s);
            res->qc_shot[i] = s;
            res->qc_weight[i] = malloc((n ? n : 1) * sizeof(float));
            res->qc_background[i] = malloc((n ? n : 1) * sizeof(float));
            res->qc_born[i] = malloc((n ? n : 1) * sizeof(float));
            if (!res->qc_weight[i] || !res->qc_background[i] || !res->qc_born[i]) bad = 1;
            ++i;
        }
        if (agree_failure(b, bad)) { lsrtm_fail("B4-W cannot allocate the QC gathers"); goto done; }
    }
    if (need_common) {
        res->w_common = calloc(cells, sizeof(double));
        sw = malloc(cells * sizeof(double));
        if (agree_failure(b, !res->w_common || !sw)) { lsrtm_fail("A-2 cannot allocate the illumination map"); goto done; }
    }
    if (need_class) {
        res->w_lambda = calloc(cells, sizeof(double));
        res->w_mu = calloc(cells, sizeof(double));
        swl = malloc(cells * sizeof(double));
        swm = malloc(cells * sizeof(double));
        if (agree_failure(b, !res->w_lambda || !res->w_mu || !swl || !swm)) { lsrtm_fail("A-2 cannot allocate class maps"); goto done; }
    }
    if (N > 0) {
        int bad = 0;
        r = calloc((size_t)b->shot_count, sizeof(float *));
        q = calloc((size_t)b->shot_count, sizeof(float *));
        if (!r || !q) bad = 1;
        for (s = 0; !bad && s < b->shot_count; ++s) {
            n = b->data_count(b->state, s);
            r[s] = malloc((n ? n : 1) * sizeof(float));
            q[s] = malloc((n ? n : 1) * sizeof(float));
            if (!r[s] || !q[s]) bad = 1;
        }
        if (agree_failure(b, bad)) { lsrtm_fail("A-2 cannot allocate the residuals"); goto done; }
    }

    /* Pass 0: J^T of the chosen data in ascending shot order (= raw image). */
    for (s = 0; s < b->shot_count; ++s) {
        const float *input = data[s];
        float *dst = N > 0 ? r[s] : tmp;
        n = b->data_count(b->state, s);
        if (b->open(b->state, s, need_f ? fbuf : NULL) != 0) { backend_fail(b, "background preparation", s); goto done; }
        if (o->data_residual) {
            for (p = 0; p < n; ++p) dst[p] = data[s][p] - fbuf[p];
            input = dst;
        } else if (N > 0 || mute) {
            memcpy(dst, data[s], n * sizeof(float));
            input = dst;
        }
        if (mute) {
            size_t nrec = n / (2u * (size_t)o->nt);
            const double *h = offset ? offset[s] : NULL;
            mute_picks(fbuf, nrec, o->nt, o->mute_threshold, o->dt, pick[s]);
            apply_weight(dst, nrec, pick[s], h, o);   /* r0 = W d_refl */
            if (dst != tmp) memcpy(tmp, dst, n * sizeof(float));
            apply_weight(tmp, nrec, pick[s], h, o);   /* W^2 d_refl */
            input = tmp;
        }
        if (is_control(o, s)) {   /* held out: residual only */
            if (b->close(b->state) != 0) { backend_fail(b, "context release", s); goto done; }
            continue;
        }
        if (b->apply_jt(b->state, input, gl, gm) != 0) { backend_fail(b, "J^T", s); b->close(b->state); goto done; }
        for (p = 0; p < cells; ++p) {
            res->image_lambda_raw[p] += gl[p];
            res->image_mu_raw[p] += gm[p];
        }
        if (need_common || need_class) {
            if (b->illuminate(b->state, need_common ? sw : NULL,
                              need_class ? swl : NULL, need_class ? swm : NULL) != 0) {
                backend_fail(b, "illumination walk", s); b->close(b->state); goto done;
            }
            for (p = 0; p < cells; ++p) {
                if (need_common) res->w_common[p] += sw[p];
                if (need_class) { res->w_lambda[p] += swl[p]; res->w_mu[p] += swm[p]; }
            }
        }
        if (b->close(b->state) != 0) { backend_fail(b, "context release", s); goto done; }
    }
    if (N == 0) { status = 0; goto done; }

    /* Preconditioner M = T (W + eps)^(-1/2), M_mu = 0 in fluid. */
    if (o->precondition == 1 && b->epsilon(b->state, res->w_common, o->kappa, &res->eps_common) != 0) {
        lsrtm_fail("A-2 epsilon: %s", b->error ? b->error(b->state) : "failed"); goto done;
    }
    if (o->precondition == 2 && (b->epsilon(b->state, res->w_lambda, o->kappa, &res->eps_lambda) != 0
                                 || b->epsilon(b->state, res->w_mu, o->kappa, &res->eps_mu) != 0)) {
        lsrtm_fail("A-2 epsilon: %s", b->error ? b->error(b->state) : "failed"); goto done;
    }
    ml = malloc(cells * sizeof(double)); mm = malloc(cells * sizeof(double));
    pl = malloc(cells * sizeof(double)); pm = malloc(cells * sizeof(double));
    sl = malloc(cells * sizeof(double)); sm = malloc(cells * sizeof(double));
    yl = calloc(cells, sizeof(double)); ym = calloc(cells, sizeof(double));
    dl = malloc(cells * sizeof(float)); dm = malloc(cells * sizeof(float));
    res->iterate_lambda = malloc((size_t)N * cells * sizeof(double));
    res->iterate_mu = malloc((size_t)N * cells * sizeof(double));
    res->misfit = calloc((size_t)N + 1, sizeof(double));
    res->adjoint_relative = calloc((size_t)N, sizeof(double));
    if (agree_failure(b, !ml || !mm || !pl || !pm || !sl || !sm || !yl || !ym || !dl || !dm
        || !res->iterate_lambda || !res->iterate_mu || !res->misfit || !res->adjoint_relative)) {
        lsrtm_fail("A-2 cannot allocate CGLS vectors"); goto done;
    }
    for (p = 0; p < cells; ++p) {
        double base = o->taper ? o->taper[p] : 1.0;
        if (o->precondition == 1) {
            ml[p] = base / sqrt(res->w_common[p] + res->eps_common);
            mm[p] = ml[p];
        } else if (o->precondition == 2) {
            ml[p] = base / sqrt(res->w_lambda[p] + res->eps_lambda);
            mm[p] = base / sqrt(res->w_mu[p] + res->eps_mu);
        } else {
            ml[p] = base; mm[p] = base;
        }
        if (o->mu[p] == 0.0f) mm[p] = 0.0;
        sl[p] = ml[p] * res->image_lambda_raw[p];
        sm[p] = mm[p] * res->image_mu_raw[p];
        pl[p] = sl[p]; pm[p] = sm[p];
    }
    sums[0] = 0.0; sums[1] = 0.0;
    for (p = 0; p < cells; ++p) sums[0] += sl[p] * sl[p] + sm[p] * sm[p];
    for (s = 0; s < b->shot_count; ++s)
        if (!is_control(o, s)) sums[1] += local_dot_f(r[s], r[s], b->data_count(b->state, s));
    if (b->sum(b->state, sums, 2) != 0) { lsrtm_fail("A-2 global reduction failed"); goto done; }
    gamma = sums[0];
    res->misfit[0] = 0.5 * sums[1];
    if (control) {
        double c = 0.0;
        for (s = 0; s < b->shot_count; ++s)
            if (is_control(o, s)) c += local_dot_f(r[s], r[s], b->data_count(b->state, s));
        if (b->sum(b->state, &c, 1) != 0) { lsrtm_fail("A-2 global reduction failed"); goto done; }
        res->control_misfit[0] = 0.5 * c;
    }
    if (!(gamma > 0.0)) { lsrtm_fail("A-2 preconditioned gradient is zero; nothing to invert"); goto done; }

    for (k = 0; k < N; ++k) {
        double delta, a, bb, alpha, misfit = 0.0, gnew;
        for (p = 0; p < cells; ++p) { dl[p] = (float)(ml[p] * pl[p]); dm[p] = (float)(mm[p] * pm[p]); }
        sums[0] = sums[1] = sums[2] = 0.0;
        for (s = 0; s < b->shot_count; ++s) {
            n = b->data_count(b->state, s);
            if (b->open(b->state, s, NULL) != 0) { backend_fail(b, "background preparation", s); goto done; }
            if (b->apply_j(b->state, dl, dm, q[s]) != 0) { backend_fail(b, "J", s); b->close(b->state); goto done; }
            if (b->close(b->state) != 0) { backend_fail(b, "context release", s); goto done; }
            if (mute) apply_weight(q[s], n / (2u * (size_t)o->nt), pick[s], offset ? offset[s] : NULL, o);
            if (is_control(o, s)) continue;
            sums[0] += local_dot_f(q[s], q[s], n);
            sums[1] += local_dot_f(q[s], r[s], n);
        }
        for (p = 0; p < cells; ++p) sums[2] += pl[p] * sl[p] + pm[p] * sm[p];
        if (b->sum(b->state, sums, 3) != 0) { lsrtm_fail("A-2 global reduction failed"); goto done; }
        delta = sums[0]; a = sums[1]; bb = sums[2];
        if (!(delta > 0.0) || !isfinite(delta)) { lsrtm_fail("A-2 ||J M p||^2 is not positive at iteration %d", k + 1); goto done; }
        res->adjoint_relative[k] = fabs(a - bb) / fmax(fabs(a), fabs(bb));
        alpha = gamma / delta;
        for (p = 0; p < cells; ++p) { yl[p] += alpha * pl[p]; ym[p] += alpha * pm[p]; }
        {
            double cmis = 0.0;
            for (s = 0; s < b->shot_count; ++s) {
                n = b->data_count(b->state, s);
                for (p = 0; p < n; ++p) r[s][p] = (float)((double)r[s][p] - alpha * (double)q[s][p]);
                if (is_control(o, s)) cmis += local_dot_f(r[s], r[s], n);
                else misfit += local_dot_f(r[s], r[s], n);
            }
            if (b->sum(b->state, &misfit, 1) != 0) { lsrtm_fail("A-2 global reduction failed"); goto done; }
            if (control) {
                if (b->sum(b->state, &cmis, 1) != 0) { lsrtm_fail("A-2 global reduction failed"); goto done; }
                res->control_misfit[k + 1] = 0.5 * cmis;
            }
        }
        res->misfit[k + 1] = 0.5 * misfit;
        for (p = 0; p < cells; ++p) {
            res->iterate_lambda[(size_t)k * cells + p] = ml[p] * yl[p];
            res->iterate_mu[(size_t)k * cells + p] = mm[p] * ym[p];
        }
        res->iterations_done = k + 1;
        if (res->misfit[k + 1] > res->misfit[k]) { res->stopped = 1; break; }
        if (k + 1 == N) break;
        /* s = M J^T r, p = s + beta p */
        memset(sl, 0, cells * sizeof(double)); memset(sm, 0, cells * sizeof(double));
        for (s = 0; s < b->shot_count; ++s) {
            if (is_control(o, s)) continue;
            if (b->open(b->state, s, NULL) != 0) { backend_fail(b, "background preparation", s); goto done; }
            const float *rin = r[s];
            if (mute) {
                n = b->data_count(b->state, s);
                memcpy(tmp, r[s], n * sizeof(float));
                apply_weight(tmp, n / (2u * (size_t)o->nt), pick[s], offset ? offset[s] : NULL, o);
                rin = tmp;
            }
            if (b->apply_jt(b->state, rin, gl, gm) != 0) { backend_fail(b, "J^T", s); b->close(b->state); goto done; }
            if (b->close(b->state) != 0) { backend_fail(b, "context release", s); goto done; }
            for (p = 0; p < cells; ++p) { sl[p] += gl[p]; sm[p] += gm[p]; }
        }
        gnew = 0.0;
        for (p = 0; p < cells; ++p) {
            sl[p] *= ml[p]; sm[p] *= mm[p];
            gnew += sl[p] * sl[p] + sm[p] * sm[p];
        }
        if (b->sum(b->state, &gnew, 1) != 0) { lsrtm_fail("A-2 global reduction failed"); goto done; }
        for (p = 0; p < cells; ++p) { pl[p] = sl[p] + (gnew / gamma) * pl[p]; pm[p] = sm[p] + (gnew / gamma) * pm[p]; }
        gamma = gnew;
        if (!(gamma > 0.0)) break;
    }

    /* True residual of the final image against the input data. */
    {
        double truth = 0.0, ctruth = 0.0;
        int iq = 0;
        size_t last = (size_t)(res->iterations_done - 1) * cells;
        for (p = 0; p < cells; ++p) {
            dl[p] = (float)res->iterate_lambda[last + p];
            dm[p] = (float)res->iterate_mu[last + p];
        }
        for (s = 0; s < b->shot_count; ++s) {
            int want_qc = is_qc(o, s);
            size_t nrec;
            n = b->data_count(b->state, s);
            nrec = n / (2u * (size_t)o->nt);
            if (b->open(b->state, s, (o->data_residual || want_qc) ? fbuf : NULL) != 0) { backend_fail(b, "background preparation", s); goto done; }
            if (b->apply_j(b->state, dl, dm, tmp) != 0) { backend_fail(b, "J", s); b->close(b->state); goto done; }
            if (b->close(b->state) != 0) { backend_fail(b, "context release", s); goto done; }
            if (want_qc) {
                memcpy(res->qc_background[iq], fbuf, n * sizeof(float));
                memcpy(res->qc_born[iq], tmp, n * sizeof(float));
                for (p = 0; p < n; ++p) res->qc_weight[iq][p] = 1.0f;
                if (mute) apply_weight(res->qc_weight[iq], nrec, pick[s], offset ? offset[s] : NULL, o);
                ++iq;
            }
            for (p = 0; p < n; ++p) {
                /* d_refl exactly as in pass 0 (FP32 subtraction). */
                float d_used = o->data_residual ? data[s][p] - fbuf[p] : data[s][p];
                tmp[p] = (float)((double)d_used - (double)tmp[p]);
            }
            if (mute) apply_weight(tmp, nrec, pick[s], offset ? offset[s] : NULL, o);
            if (is_control(o, s)) ctruth += local_dot_f(tmp, tmp, n);
            else truth += local_dot_f(tmp, tmp, n);
        }
        if (b->sum(b->state, &truth, 1) != 0) { lsrtm_fail("A-2 global reduction failed"); goto done; }
        res->true_misfit = 0.5 * truth;
        if (control) {
            if (b->sum(b->state, &ctruth, 1) != 0) { lsrtm_fail("A-2 global reduction failed"); goto done; }
            res->control_true_misfit = 0.5 * ctruth;
        }
    }
    status = 0;

done:
    if (r) for (s = 0; s < b->shot_count; ++s) free(r[s]);
    if (q) for (s = 0; s < b->shot_count; ++s) free(q[s]);
    if (pick) for (s = 0; s < b->shot_count; ++s) free(pick[s]);
    if (offset) for (s = 0; s < b->shot_count; ++s) free(offset[s]);
    free(r); free(q); free(pick); free(offset);
    free(gl); free(gm); free(sw); free(swl); free(swm);
    free(ml); free(mm); free(pl); free(pm); free(sl); free(sm); free(yl); free(ym);
    free(fbuf); free(tmp); free(dl); free(dm);
    if (status != 0) denise_elastic_psv_lsrtm_result_destroy(res);
    return status;
}

/* ------------------------------------------------------------------ */
/* Serial CPU backend                                                  */
/* ------------------------------------------------------------------ */
struct serial_backend {
    const struct denise_elastic_psv_migration_request *request;
    struct denise_elastic_psv_born *context;
    size_t trajectory_bytes;
    int segments;
    int epsilon_failed;
};

static size_t serial_data_count(void *state, int shot) {
    struct serial_backend *b = (struct serial_backend *)state;
    return (size_t)b->request->nt * (size_t)b->request->shots[shot].receiver_count * 2u;
}

static int serial_open(void *state, int shot, float *background) {
    struct serial_backend *b = (struct serial_backend *)state;
    const struct denise_elastic_psv_migration_request *q = b->request;
    const struct denise_elastic_psv_migration_shot *s = &q->shots[shot];
    struct denise_elastic_psv_born_config c;
    size_t estimate;
    int status;
    memset(&c, 0, sizeof(c));
    c.nx = q->nx; c.ny = q->ny; c.nt = q->nt; c.fw = q->fw; c.dh = q->dh; c.dt = q->dt;
    c.l = q->l; c.invmat1 = q->invmat1; c.fdorder = q->fdorder; c.ndt = q->ndt;
    c.dtinv = q->dtinv; c.free_surface = q->free_surface; c.boundary = q->boundary;
    c.mpi_size = q->mpi_size; c.receiver_components = q->receiver_components;
    c.lambda = q->lambda; c.mu = q->mu; c.rho = q->rho;
    c.source_i = s->source_i; c.source_j = s->source_j; c.source_samples = s->source_samples;
    c.receiver_count = s->receiver_count; c.receiver_i = s->receiver_i; c.receiver_j = s->receiver_j;
    c.cpml_enabled = q->cpml_enabled; c.pml_reflection = q->pml_reflection;
    c.pml_power = q->pml_power; c.pml_kmax = q->pml_kmax; c.pml_fpml = q->pml_fpml;
    c.pml_damping_speed = q->pml_damping_speed;
    if (denise_elastic_psv_born_create(&c, &b->context) != 0) return -1;
    /* Same storage selection as the M9c migration driver. */
    status = denise_elastic_psv_born_estimate_replay_storage(b->context, b->segments, &estimate);
    if (status == 0 && estimate && estimate < b->trajectory_bytes
        && denise_elastic_psv_born_set_replay_segments(b->context, b->segments) != 0) return -1;
    if (status != 0 || !estimate) return -1;
    return denise_elastic_psv_born_prepare(b->context, background);
}

static int serial_apply_j(void *state, const float *dl, const float *dm, float *data) {
    struct serial_backend *b = (struct serial_backend *)state;
    return denise_elastic_psv_born_apply_j(b->context, dl, dm, data);
}

static int serial_apply_jt(void *state, const float *data, double *gl, double *gm) {
    struct serial_backend *b = (struct serial_backend *)state;
    return denise_elastic_psv_born_apply_jt(b->context, data, gl, gm);
}

static int serial_illuminate(void *state, double *w, double *wl, double *wm) {
    struct serial_backend *b = (struct serial_backend *)state;
    struct denise_elastic_psv_illumination_maps maps;
    size_t cells = (size_t)b->request->nx * (size_t)b->request->ny;
    maps.w = w; maps.wl = wl; maps.wm = wm; maps.cells = cells;
    if (w) memset(w, 0, cells * sizeof(double));
    if (wl) memset(wl, 0, cells * sizeof(double));
    if (wm) memset(wm, 0, cells * sizeof(double));
    return denise_elastic_psv_born_visit_background(
        b->context, denise_elastic_psv_illumination_maps_visitor, &maps);
}

static int serial_close(void *state) {
    struct serial_backend *b = (struct serial_backend *)state;
    denise_elastic_psv_born_destroy(&b->context);
    return 0;
}

static int serial_sum(void *state, double *values, int count) {
    (void)state; (void)values; (void)count;
    return 0;
}

static int serial_epsilon(void *state, const double *w, double kappa, double *eps) {
    struct serial_backend *b = (struct serial_backend *)state;
    int status = denise_elastic_psv_illumination_epsilon(
        w, (size_t)b->request->nx * (size_t)b->request->ny, kappa, eps);
    b->epsilon_failed = status != 0;
    return status;
}

int denise_elastic_psv_lsrtm_request_offsets(
        const struct denise_elastic_psv_migration_request *q, int shot, double *offset) {
    const struct denise_elastic_psv_migration_shot *s;
    int k;
    if (!q || !offset || shot < 0 || shot >= q->shot_count) return -1;
    s = &q->shots[shot];
    for (k = 0; k < s->receiver_count; ++k)
        offset[k] = (double)q->dh * (double)(s->receiver_i[k] - s->source_i);
    return 0;
}

static int serial_offsets(void *state, int shot, double *offset) {
    struct serial_backend *b = (struct serial_backend *)state;
    return denise_elastic_psv_lsrtm_request_offsets(b->request, shot, offset);
}

static const char *serial_error(void *state) {
    struct serial_backend *b = (struct serial_backend *)state;
    return b->epsilon_failed ? denise_elastic_psv_image_conditioning_last_error()
                             : denise_elastic_psv_born_last_error();
}

int denise_elastic_psv_lsrtm(
        const struct denise_elastic_psv_migration_request *request,
        const struct denise_elastic_psv_lsrtm_options *options,
        struct denise_elastic_psv_lsrtm_result *result) {
    struct serial_backend state;
    struct denise_elastic_psv_lsrtm_backend backend;
    const float **data = NULL;
    size_t cells = 0;
    int s, status;
    if (result) memset(result, 0, sizeof(*result));
    if (denise_elastic_psv_migration_validate(request, &cells, &state.trajectory_bytes) != 0)
        return lsrtm_fail("A-2 request: %s", denise_elastic_psv_migration_last_error());
    state.request = request;
    state.context = NULL;
    state.epsilon_failed = 0;
    state.segments = request->nt < 32 ? request->nt : 32;
    data = (const float **)malloc((size_t)request->shot_count * sizeof(*data));
    if (!data) return lsrtm_fail("A-2 cannot allocate the shot table");
    for (s = 0; s < request->shot_count; ++s) data[s] = request->shots[s].migration_data;
    memset(&backend, 0, sizeof(backend));
    backend.state = &state; backend.cells = cells; backend.shot_count = request->shot_count;
    backend.data_count = serial_data_count; backend.open = serial_open;
    backend.apply_j = serial_apply_j; backend.apply_jt = serial_apply_jt;
    backend.illuminate = serial_illuminate; backend.close = serial_close;
    backend.sum = serial_sum; backend.epsilon = serial_epsilon; backend.error = serial_error;
    backend.trace_offsets = serial_offsets;
    status = denise_elastic_psv_lsrtm_run(&backend, data, options, result);
    denise_elastic_psv_born_destroy(&state.context);
    free(data);
    return status;
}
