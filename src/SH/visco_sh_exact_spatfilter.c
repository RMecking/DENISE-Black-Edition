/* SH-SPATFILTER-01: Gaussian smoothing S = K^T K of the search direction of
 * the exact viscoelastic SH FWI (SPATFILTER 3 and 4).
 * Contract: docs/sh_spatfilter_01_contract.md, section 3.
 *
 * K is row-normalised over the update mask M: K(c, c') = g_c(c' - c) / N(c)
 * for c, c' in M. All sums run in double on the global grid; every rank of the
 * shot group gathers the field, filters it identically and keeps its own
 * cells, so the result does not depend on NPROCX x NPROCY. The unit never
 * calls err(). */
#include "fd.h"

#define SPATFILTER_MIN_SIGMA 1.5

static size_t sf_cells(const struct visco_sh_exact_spatfilter *f) {
    return (size_t)f->nxg * (size_t)f->nyg;
}

void visco_sh_exact_spatfilter_free(struct visco_sh_exact_spatfilter *f) {
    if (f == NULL) return;
    free(f->mask); free(f->norm); free(f->sx); free(f->sz);
    free(f->a); free(f->b); free(f->c); free(f->local);
    memset(f, 0, sizeof(*f));
}

static int sf_rows_valid(float **field, int ny) {
    int j;
    if (field == NULL) return 0;
    for (j = 1; j <= ny; ++j)
        if (field[j] == NULL) return 0;
    return 1;
}

/* Gather own cells (float** or local double array) into a zeroed global
 * double array; MPI_SUM over the group (exact: one non-zero term per cell). */
static int sf_gather_float(const struct visco_sh_exact_spatfilter *f,
                           float **field, double *global) {
    int i, j;
    memset(global, 0, sf_cells(f) * sizeof(double));
    for (j = 1; j <= f->ny; ++j)
        for (i = 1; i <= f->nx; ++i)
            global[(size_t)(f->pos_y * f->ny + j - 1) * f->nxg +
                   (size_t)(f->pos_x * f->nx + i - 1)] = (double)field[j][i];
    if (MPI_Allreduce(MPI_IN_PLACE, global, (int)sf_cells(f), MPI_DOUBLE,
                      MPI_SUM, denise_sh_group_comm()) != MPI_SUCCESS) return -9;
    return 0;
}

static int sf_gather_local(const struct visco_sh_exact_spatfilter *f,
                           const double *local, double *global) {
    int i, j;
    memset(global, 0, sf_cells(f) * sizeof(double));
    for (j = 1; j <= f->ny; ++j)
        for (i = 1; i <= f->nx; ++i)
            global[(size_t)(f->pos_y * f->ny + j - 1) * f->nxg +
                   (size_t)(f->pos_x * f->nx + i - 1)] =
                    local[(size_t)(j - 1) * f->nx + (size_t)(i - 1)];
    if (MPI_Allreduce(MPI_IN_PLACE, global, (int)sf_cells(f), MPI_DOUBLE,
                      MPI_SUM, denise_sh_group_comm()) != MPI_SUCCESS) return -9;
    return 0;
}

static void sf_scatter_local(const struct visco_sh_exact_spatfilter *f,
                             const double *global, double *local) {
    int i, j;
    for (j = 1; j <= f->ny; ++j)
        for (i = 1; i <= f->nx; ++i)
            local[(size_t)(j - 1) * f->nx + (size_t)(i - 1)] =
                    global[(size_t)(f->pos_y * f->ny + j - 1) * f->nxg +
                           (size_t)(f->pos_x * f->nx + i - 1)];
}

/* 1D weights exp(-d^2 / (2 a^2)), a = sigma / sqrt(2), d = -r..r. */
static int sf_radius(double sigma) {
    return (int)ceil(3.0 * sigma);
}

static void sf_weights(double sigma, int r, double *w) {
    double a2 = sigma * sigma / 2.0;
    int d;
    for (d = -r; d <= r; ++d) w[d + r] = exp(-(double)(d * d) / (2.0 * a2));
}

/* Mode 3: out = G * in (separable, zero outside the grid); tmp is scratch. */
static void sf_conv_const(const struct visco_sh_exact_spatfilter *f,
                          const double *in, double *out, double *tmp,
                          const double *w, int r) {
    int nxg = f->nxg, nyg = f->nyg, i, j, d, lo, hi;
    double s;

    for (j = 0; j < nyg; ++j) {
        const double *row = in + (size_t)j * nxg;
        double *t = tmp + (size_t)j * nxg;
        for (i = 0; i < nxg; ++i) {
            lo = (i - r < 0) ? -i : -r;
            hi = (i + r > nxg - 1) ? nxg - 1 - i : r;
            s = 0.0;
            for (d = lo; d <= hi; ++d) s += w[d + r] * row[i + d];
            t[i] = s;
        }
    }
    for (j = 0; j < nyg; ++j) {
        lo = (j - r < 0) ? -j : -r;
        hi = (j + r > nyg - 1) ? nyg - 1 - j : r;
        for (i = 0; i < nxg; ++i) {
            s = 0.0;
            for (d = lo; d <= hi; ++d) s += w[d + r] * tmp[(size_t)(j + d) * nxg + i];
            out[(size_t)j * nxg + i] = s;
        }
    }
}

/* Mode 4: per-row kernel of target cell (I, J) in M. */
static double sf_row_sum(const struct visco_sh_exact_spatfilter *f, int I, int J,
                         const double *in, double *wx, double *wz) {
    size_t k = (size_t)J * f->nxg + I;
    int rx = sf_radius(f->sx[k]), rz = sf_radius(f->sz[k]), dx, dz, i0, i1, j0, j1;
    double s = 0.0, t;

    sf_weights(f->sx[k], rx, wx);
    sf_weights(f->sz[k], rz, wz);
    i0 = (I - rx < 0) ? -I : -rx;  i1 = (I + rx > f->nxg - 1) ? f->nxg - 1 - I : rx;
    j0 = (J - rz < 0) ? -J : -rz;  j1 = (J + rz > f->nyg - 1) ? f->nyg - 1 - J : rz;
    for (dz = j0; dz <= j1; ++dz) {
        const double *row = in + (size_t)(J + dz) * f->nxg + I;
        t = 0.0;
        for (dx = i0; dx <= i1; ++dx) t += wx[dx + rx] * row[dx];
        s += wz[dz + rz] * t;
    }
    return s;
}

static void sf_row_scatter(const struct visco_sh_exact_spatfilter *f, int I, int J,
                           double value, double *out, double *wx, double *wz) {
    size_t k = (size_t)J * f->nxg + I;
    int rx = sf_radius(f->sx[k]), rz = sf_radius(f->sz[k]), dx, dz, i0, i1, j0, j1;

    sf_weights(f->sx[k], rx, wx);
    sf_weights(f->sz[k], rz, wz);
    i0 = (I - rx < 0) ? -I : -rx;  i1 = (I + rx > f->nxg - 1) ? f->nxg - 1 - I : rx;
    j0 = (J - rz < 0) ? -J : -rz;  j1 = (J + rz > f->nyg - 1) ? f->nyg - 1 - J : rz;
    for (dz = j0; dz <= j1; ++dz) {
        double *row = out + (size_t)(J + dz) * f->nxg + I;
        double vz = wz[dz + rz] * value;
        for (dx = i0; dx <= i1; ++dx) row[dx] += wx[dx + rx] * vz;
    }
}

static int sf_max_radius(const struct visco_sh_exact_spatfilter *f) {
    int r = sf_radius(f->sx_max), rz = sf_radius(f->sz_max);
    return (rz > r) ? rz : r;
}

/* out = S in on global arrays (out may not alias in). */
int visco_sh_exact_spatfilter_apply_global(const struct visco_sh_exact_spatfilter *f,
        const double *in, double *out) {
    size_t n, k;
    int r, I, J;
    double *w, *wz;

    if ((f == NULL) || !f->ready || (in == NULL) || (out == NULL)) return -1;
    n = sf_cells(f);
    r = sf_max_radius(f);
    w = (double *)malloc((size_t)(2 * r + 1) * sizeof(double));
    wz = (double *)malloc((size_t)(2 * r + 1) * sizeof(double));
    if ((w == NULL) || (wz == NULL)) { free(w); free(wz); return -2; }

    for (k = 0; k < n; ++k) f->a[k] = f->mask[k] * in[k];          /* m v */
    if (f->mode == 3) {
        int rr = sf_radius(f->sx_max);
        sf_weights(f->sx_max, rr, w);
        sf_conv_const(f, f->a, f->b, f->c, w, rr);                     /* G (m v) */
        for (k = 0; k < n; ++k)                                        /* m (K v) / N */
            f->a[k] = (f->mask[k] == 1.0) ? f->b[k] / (f->norm[k] * f->norm[k]) : 0.0;
        sf_conv_const(f, f->a, f->b, f->c, w, rr);
        for (k = 0; k < n; ++k) out[k] = f->mask[k] * f->b[k];
    } else {
        for (J = 0; J < f->nyg; ++J)                                   /* u = K v */
            for (I = 0; I < f->nxg; ++I) {
                k = (size_t)J * f->nxg + I;
                f->b[k] = (f->mask[k] == 1.0) ? sf_row_sum(f, I, J, f->a, w, wz) / f->norm[k] : 0.0;
            }
        memset(f->c, 0, n * sizeof(double));                           /* K^T u */
        for (J = 0; J < f->nyg; ++J)
            for (I = 0; I < f->nxg; ++I) {
                k = (size_t)J * f->nxg + I;
                if (f->mask[k] == 1.0)
                    sf_row_scatter(f, I, J, f->b[k] / f->norm[k], f->c, w, wz);
            }
        for (k = 0; k < n; ++k) out[k] = f->mask[k] * f->c[k];
    }
    free(w); free(wz);
    return 0;
}

/* LBFGS callback: field (own cells, (j-1)*nx + (i-1)) <- S field. Collective. */
int visco_sh_exact_spatfilter_apply(void *context, double *field) {
    struct visco_sh_exact_spatfilter *f = (struct visco_sh_exact_spatfilter *)context;
    double *in, *out;
    int status;

    if ((f == NULL) || !f->ready || (field == NULL)) return -1;
    in = (double *)malloc(sf_cells(f) * sizeof(double));
    out = (double *)malloc(sf_cells(f) * sizeof(double));
    if ((in == NULL) || (out == NULL)) { free(in); free(out); return -2; }
    status = sf_gather_local(f, field, in);
    if (status == 0) status = visco_sh_exact_spatfilter_apply_global(f, in, out);
    if (status == 0) sf_scatter_local(f, out, field);
    free(in); free(out);
    return status;
}

/* Stage start (collective): mask, widths, Cbar and N from the stage's start
 * model. Returns 0, or a negative code (same on every rank). */
int visco_sh_exact_spatfilter_begin_stage(struct visco_sh_exact_spatfilter *f,
        int mode, float wd_damp, float wd_damp1, float fc_end, float dh,
        int invmat1, float **base_primary, float **base_rho, float **update_mask,
        int nx, int ny, int pos_x, int pos_y, int nxg, int nyg) {
    int local_bad = 0, any_bad = 0, I, J;
    size_t n, k;
    double count = 0.0, sum = 0.0, *vs, *w, *wz, s;

    if (f == NULL) return -1;
    visco_sh_exact_spatfilter_free(f);
    if (((mode != 3) && (mode != 4)) || !isfinite(wd_damp) || !(wd_damp > 0.0f) ||
            ((mode == 4) && (!isfinite(wd_damp1) || !(wd_damp1 > 0.0f))) ||
            !isfinite(fc_end) || !(fc_end > 0.0f) || !isfinite(dh) || !(dh > 0.0f) ||
            ((invmat1 != 1) && (invmat1 != 3)) || (nx < 1) || (ny < 1) ||
            (nxg < nx) || (nyg < ny) ||
            !sf_rows_valid(base_primary, ny) || !sf_rows_valid(base_rho, ny) ||
            !sf_rows_valid(update_mask, ny)) local_bad = 1;
    if (MPI_Allreduce(&local_bad, &any_bad, 1, MPI_INT, MPI_MAX,
                      denise_sh_group_comm()) != MPI_SUCCESS) return -9;
    if (any_bad) return -3;

    f->mode = mode; f->nx = nx; f->ny = ny; f->pos_x = pos_x; f->pos_y = pos_y;
    f->nxg = nxg; f->nyg = nyg;
    n = sf_cells(f);
    f->mask = (double *)calloc(n, sizeof(double));
    f->norm = (double *)calloc(n, sizeof(double));
    f->sx = (double *)calloc(n, sizeof(double));
    f->sz = (double *)calloc(n, sizeof(double));
    f->a = (double *)calloc(n, sizeof(double));
    f->b = (double *)calloc(n, sizeof(double));
    f->c = (double *)calloc(n, sizeof(double));
    f->local = (double *)calloc((size_t)nx * (size_t)ny, sizeof(double));
    vs = (double *)calloc(n, sizeof(double));
    local_bad = (f->mask == NULL) || (f->norm == NULL) || (f->sx == NULL) ||
                (f->sz == NULL) || (f->a == NULL) || (f->b == NULL) ||
                (f->c == NULL) || (f->local == NULL) || (vs == NULL);
    if (MPI_Allreduce(&local_bad, &any_bad, 1, MPI_INT, MPI_MAX,
                      denise_sh_group_comm()) != MPI_SUCCESS) any_bad = 1;
    if (any_bad) { free(vs); visco_sh_exact_spatfilter_free(f); return -2; }

    /* Vs on own cells (0 outside the mask), then gathered. */
    for (J = 1; J <= ny; ++J)
        for (I = 1; I <= nx; ++I) {
            double m = (double)update_mask[J][I], v;
            if ((m != 0.0) && (m != 1.0)) local_bad = 1;
            v = (invmat1 == 1) ? (double)base_primary[J][I]
                               : sqrt((double)base_primary[J][I] / (double)base_rho[J][I]);
            if ((m == 1.0) && (!isfinite(v) || !(v > 0.0))) local_bad = 1;
            f->local[(size_t)(J - 1) * nx + (size_t)(I - 1)] = (m == 1.0) ? v : 0.0;
        }
    if ((sf_gather_float(f, update_mask, f->mask) != 0) ||
            (sf_gather_local(f, f->local, vs) != 0)) { free(vs); visco_sh_exact_spatfilter_free(f); return -9; }
    if (MPI_Allreduce(&local_bad, &any_bad, 1, MPI_INT, MPI_MAX,
                      denise_sh_group_comm()) != MPI_SUCCESS) any_bad = 1;
    if (any_bad) { free(vs); visco_sh_exact_spatfilter_free(f); return -4; }

    for (k = 0; k < n; ++k)
        if (f->mask[k] == 1.0) { count += 1.0; sum += vs[k]; }
    if (!(count > 0.0)) { free(vs); visco_sh_exact_spatfilter_free(f); return -5; }
    f->cbar = sum / count;

    f->sx_min = f->sz_min = HUGE_VAL;
    f->sx_max = f->sz_max = 0.0;
    for (k = 0; k < n; ++k) {
        if (mode == 3) {
            f->sx[k] = f->sz[k] = (double)wd_damp * f->cbar / (double)fc_end / 4.0 / (double)dh;
        } else {
            double base = vs[k] / (double)fc_end / 4.0 / (double)dh;
            f->sx[k] = (double)wd_damp * base;
            f->sz[k] = (double)wd_damp1 * base;
            if (f->sx[k] < SPATFILTER_MIN_SIGMA) f->sx[k] = SPATFILTER_MIN_SIGMA;
            if (f->sz[k] < SPATFILTER_MIN_SIGMA) f->sz[k] = SPATFILTER_MIN_SIGMA;
        }
        if (f->mask[k] != 1.0) continue;
        if (f->sx[k] < f->sx_min) f->sx_min = f->sx[k];
        if (f->sx[k] > f->sx_max) f->sx_max = f->sx[k];
        if (f->sz[k] < f->sz_min) f->sz_min = f->sz[k];
        if (f->sz[k] > f->sz_max) f->sz_max = f->sz[k];
    }
    free(vs);
    if (mode == 3) {   /* all cells carry the same width */
        f->sx_min = f->sx_max = f->sz_min = f->sz_max = f->sx[0];
    }
    if (!isfinite(f->sx_max) || !isfinite(f->sz_max) || !(f->sx_min > 0.0) ||
            !(f->sz_min > 0.0) || (sf_radius(f->sx_max) > 2 * (nxg + nyg))) {
        visco_sh_exact_spatfilter_free(f);
        return -6;
    }

    /* N(c) = sum over M of g_c; positive on M since g_c(0) = 1. */
    w = (double *)malloc((size_t)(2 * sf_max_radius(f) + 1) * sizeof(double));
    wz = (double *)malloc((size_t)(2 * sf_max_radius(f) + 1) * sizeof(double));
    if ((w == NULL) || (wz == NULL)) { free(w); free(wz); visco_sh_exact_spatfilter_free(f); return -2; }
    if (mode == 3) {
        int rr = sf_radius(f->sx_max);
        sf_weights(f->sx_max, rr, w);
        sf_conv_const(f, f->mask, f->norm, f->c, w, rr);
        for (k = 0; k < n; ++k) if (f->mask[k] != 1.0) f->norm[k] = 0.0;
    } else {
        for (J = 0; J < nyg; ++J)
            for (I = 0; I < nxg; ++I) {
                k = (size_t)J * nxg + I;
                s = (f->mask[k] == 1.0) ? sf_row_sum(f, I, J, f->mask, w, wz) : 0.0;
                f->norm[k] = s;
            }
    }
    free(w); free(wz);
    f->ready = 1;
    return 0;
}

/* Fallback direction: work_c = M^(1/2) S M^(1/2) g_c for classes with a
 * positive weight (0 otherwise), M = metric (NULL: 1); then the unchanged
 * SH-OPT-SCALE-01 scaled step. Collective. */
int visco_sh_exact_spatfilter_build_step(struct visco_sh_exact_spatfilter *f,
        const struct visco_sh_exact_optimizer_boundary *boundary,
        const struct visco_sh_exact_step_scaling *scaling, float **metric,
        float **work_primary, float **work_rho, float **work_q) {
    struct visco_sh_exact_optimizer_boundary filtered;
    float **grad[3], **work[3], weights[3];
    int local_bad = 0, any_bad = 0, c, i, j, status;
    size_t k;

    if ((f == NULL) || !f->ready || (boundary == NULL) || (scaling == NULL) ||
            (boundary->nx != f->nx) || (boundary->ny != f->ny) ||
            !sf_rows_valid(work_primary, f->ny) || !sf_rows_valid(work_rho, f->ny) ||
            !sf_rows_valid(work_q, f->ny) ||
            ((metric != NULL) && !sf_rows_valid(metric, f->ny))) local_bad = 1;
    if (MPI_Allreduce(&local_bad, &any_bad, 1, MPI_INT, MPI_MAX,
                      denise_sh_group_comm()) != MPI_SUCCESS) return -9;
    if (any_bad) return -16;

    grad[0] = boundary->grad_raw_primary; grad[1] = boundary->grad_raw_rho;
    grad[2] = boundary->grad_raw_q;
    work[0] = work_primary; work[1] = work_rho; work[2] = work_q;
    weights[0] = scaling->weight_primary; weights[1] = scaling->weight_rho;
    weights[2] = scaling->weight_q;
    for (c = 0; c < 3; ++c) {
        if (!(weights[c] > 0.0f)) {
            for (j = 1; j <= f->ny; ++j)
                for (i = 1; i <= f->nx; ++i) work[c][j][i] = 0.0f;
            continue;
        }
        for (j = 1; j <= f->ny; ++j)
            for (i = 1; i <= f->nx; ++i) {
                double p = (metric != NULL) ? sqrt((double)metric[j][i]) : 1.0;
                f->local[(size_t)(j - 1) * f->nx + (size_t)(i - 1)] = p * (double)grad[c][j][i];
            }
        status = visco_sh_exact_spatfilter_apply(f, f->local);
        if (status != 0) return status;
        for (j = 1; j <= f->ny; ++j)
            for (i = 1; i <= f->nx; ++i) {
                double p = (metric != NULL) ? sqrt((double)metric[j][i]) : 1.0;
                k = (size_t)(j - 1) * f->nx + (size_t)(i - 1);
                work[c][j][i] = (float)(p * f->local[k]);
            }
    }
    filtered = *boundary;
    filtered.grad_raw_primary = work_primary;
    filtered.grad_raw_rho = work_rho;
    filtered.grad_raw_q = work_q;
    return visco_sh_exact_build_scaled_steepest_step(&filtered, scaling);
}
