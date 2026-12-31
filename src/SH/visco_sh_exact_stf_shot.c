/* SH-S3: per-shot source time function estimation in the exact viscoelastic
 * SH multi-shot wrappers (objective and objective/gradient).
 *
 * Per shot: impulse source e_1 (sample 1), stage filter B on it and on the
 * observed traces (SH-S2), impulse forward (mode 2: receiver traces only, no
 * trajectory, no energy), gather of the basis traces and weights to the root
 * of the shot group (MYID_SHOT 0), estimation there
 * (src/SH/visco_sh_exact_stf.c), broadcast of the signal v in the group,
 * and the forward source B v.  The shot objective is D(v) + eps/2 |v|^2.
 * Per stage: eps of every shot (frozen at its first evaluation) and, for
 * INV_STF = 3, the fixed signal of every shot; with shot groups (SH-K8) the
 * state of a shot lives on the root of the group that computes the shot.
 * Contract: docs/sh_s3_stf_contract.md.  Equal trace weights and the lower
 * offset limit of the estimation (records 209-210, INV_STF = 3):
 * docs/sh_quellsignal_01_contract.md. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fd.h"
#include "exact_sh_receivers.h"
#include "exact_sh_data_ops.h"
#include "exact_sh_collective.h"

#define STF_TOL 1.0e-11
#define STF_MAXIT 5000

static struct {
    int stage, mode, nshots, nw;
    double eps_rel;
    double *eps;        /* [nshots+1], < 0: not yet set in this stage */
    double *v_fixed;    /* [(nshots+1)*nw], INV_STF = 3 */
    int *fixed_set;     /* [nshots+1] */
    double *v_last;     /* [(nshots+1)*nw], last signal per shot (output) */
    int *last_set;
    double *d_last, *e_last;   /* [nshots+1] data term D and eps term E (log) */
    double *scale;             /* [nshots+1] amplitude factor in v (record 209), else 1 */
    double *res_last;          /* [nshots+1] true relative residual of the last solve */
    int *it_last;              /* [nshots+1] PCG iterations of the last solve (0: fixed) */
    double dterm_shot;         /* D of the last prepared shot, every rank */
    int max_iterations;
} stfs;

static void stf_free(void) {
    free(stfs.eps); free(stfs.v_fixed); free(stfs.fixed_set);
    free(stfs.v_last); free(stfs.last_set);
    free(stfs.d_last); free(stfs.e_last); free(stfs.res_last); free(stfs.it_last);
    free(stfs.scale);
    memset(&stfs, 0, sizeof(stfs));
}

int visco_sh_exact_stf_nw(void) {
    extern float STF_LENGTH, TIME, DT;
    extern int NT;
    double length = (STF_LENGTH < 0.0f) ? 0.5 * (double)TIME : (double)STF_LENGTH;
    double n;
    /* the driver validates the stages before it sets NT = iround(TIME/DT) */
    int nt = iround(TIME / DT);
    if (!isfinite(length) || !(DT > 0.0f) || (nt < 1)) return 0;
    if ((NT > 0) && (NT != nt)) return 0;
    n = floor(length / (double)DT + 0.5);
    if (n < 1.0) return 0;
    if (n > (double)nt) n = (double)nt;
    return (int)n;
}

/* Per-stage validation of the SH-S3 controls (local; caller decides
 * collectively).  Returns 1 if valid. */
int visco_sh_exact_stf_config_valid(void) {
    extern int INV_STF, NORMALIZE;
    extern float EPS_STF, OFFSETC_STF;
    if (INV_STF == 0) return 1;
    if ((INV_STF != 1) && (INV_STF != 3)) return 0;
    if (!isfinite(EPS_STF) || !(EPS_STF > 0.0f)) return 0;
    /* OFFSETC_STF (m): 0 = off; > 0 restricts the estimation to traces with
     * offset < OFFSETC_STF (legacy stf.c), only with the fixed signal of
     * INV_STF = 3; variable projection needs the weights of Phi. */
    if (!isfinite(OFFSETC_STF) || (OFFSETC_STF < 0.0f)) return 0;
    if ((INV_STF == 1) && (OFFSETC_STF != 0.0f)) return 0;
    if (NORMALIZE != 0) return 0;
    if (visco_sh_exact_stf_nw() < 1) return 0;
    return 1;
}

int visco_sh_exact_stf_selection_on(void) {
    extern int STF_TRACE_NORM;
    extern float STF_OFFSET_MIN;
    return (STF_TRACE_NORM != 0) || (STF_OFFSET_MIN != 0.0f);
}

/* Offset range of the estimation of INV_STF = 3 (binary32 offset in m). */
int visco_sh_exact_stf_offset_used(float offset) {
    extern float OFFSETC_STF, STF_OFFSET_MIN;
    return (offset >= STF_OFFSET_MIN) && ((OFFSETC_STF == 0.0f) || (offset < OFFSETC_STF));
}

/* Records 209-210 in the current stage: NULL or the violated condition. */
const char *visco_sh_exact_stf_selection_violated(void) {
    extern int STF_TRACE_NORM, INV_STF, LNORM;
    extern float STF_OFFSET_MIN, OFFSETC_STF;
    if ((STF_TRACE_NORM != 0) && (STF_TRACE_NORM != 1)) return "STF_TRACE_NORM must be 0 or 1";
    if (!isfinite(STF_OFFSET_MIN) || (STF_OFFSET_MIN < 0.0f))
        return "STF_OFFSET_MIN must be finite and >= 0";
    if (INV_STF == 0) return NULL;
    if (INV_STF != 3) return "they work with INV_STF 0 or 3 only";
    if ((OFFSETC_STF > 0.0f) && !(STF_OFFSET_MIN < OFFSETC_STF))
        return "STF_OFFSET_MIN must be smaller than OFFSETC_STF";
    if ((STF_TRACE_NORM == 1) && (LNORM != 5)) return "STF_TRACE_NORM 1 requires LNORM 5";
    return NULL;
}

int visco_sh_exact_stf_active(void) {
    return stfs.mode != 0;
}

/* Called on every rank at the start of each workflow stage (after the
 * stage's workflow row was read).  Local status. */
int visco_sh_exact_stf_stage_begin(int stage, int nshots) {
    extern int INV_STF;
    extern float EPS_STF;
    int s;
    stf_free();
    if (INV_STF == 0) return 0;
    if (!visco_sh_exact_stf_config_valid() || (nshots < 1)) return -1;
    stfs.stage = stage;
    stfs.mode = INV_STF;
    stfs.nshots = nshots;
    stfs.nw = visco_sh_exact_stf_nw();
    stfs.eps_rel = (double)EPS_STF;
    stfs.eps = (double *)malloc((size_t)(nshots + 1) * sizeof(double));
    stfs.fixed_set = (int *)calloc((size_t)(nshots + 1), sizeof(int));
    stfs.last_set = (int *)calloc((size_t)(nshots + 1), sizeof(int));
    stfs.v_fixed = (double *)calloc((size_t)(nshots + 1) * stfs.nw, sizeof(double));
    stfs.v_last = (double *)calloc((size_t)(nshots + 1) * stfs.nw, sizeof(double));
    stfs.d_last = (double *)calloc((size_t)(nshots + 1), sizeof(double));
    stfs.e_last = (double *)calloc((size_t)(nshots + 1), sizeof(double));
    stfs.scale = (double *)malloc((size_t)(nshots + 1) * sizeof(double));
    stfs.res_last = (double *)calloc((size_t)(nshots + 1), sizeof(double));
    stfs.it_last = (int *)calloc((size_t)(nshots + 1), sizeof(int));
    if (!stfs.eps || !stfs.fixed_set || !stfs.last_set || !stfs.v_fixed || !stfs.v_last ||
            !stfs.d_last || !stfs.e_last || !stfs.res_last || !stfs.it_last || !stfs.scale) {
        stf_free();
        return -2;
    }
    for (s = 0; s <= nshots; ++s) { stfs.eps[s] = -1.0; stfs.scale[s] = 1.0; }
    return 0;
}

/* SH-K8: per-shot rows of the stage state, copied from the group that
 * computed the shot (group (s-1) % G).  doubles: eps, D, E, relres, nw
 * signal values; ints: last_set, it_last. */
#define STF_ROW_D(nw) (4 + (nw))
#define STF_ROW_I 2

static void stf_pack_row(int s, double *d, int *k) {
    d[0] = stfs.eps[s]; d[1] = stfs.d_last[s]; d[2] = stfs.e_last[s];
    d[3] = stfs.res_last[s];
    memcpy(d + 4, stfs.v_last + (size_t)s * stfs.nw, (size_t)stfs.nw * sizeof(double));
    k[0] = stfs.last_set[s]; k[1] = stfs.it_last[s];
}

/* MYID 0 writes <prefix>_stage_<s>_it_<k>.stf (nshots rows of nw binary32).
 * Call on every rank.  With shot groups the roots of the groups (DOMAIN_COMM
 * of MYID_SHOT 0, rank = group) send their rows to MYID 0 first; each row is
 * taken as a copy from the group that computed the shot.  Local status. */
int visco_sh_exact_stf_write(const char *prefix, int stage, int iteration) {
    extern int MYID, MYID_SHOT;
    extern MPI_Comm DOMAIN_COMM;
    char name[STRING_SIZE2];
    FILE *fp = NULL;
    float *row = NULL;
    double *d_rows = NULL, *d_all = NULL;
    int *i_rows = NULL, *i_all = NULL;
    int s, j, status = 0, groups = visco_sh_exact_group_count();
    int nd = STF_ROW_D(stfs.nw), nshots = stfs.nshots;
    if (stfs.mode == 0 || MYID_SHOT != 0) return 0;
    d_rows = (double *)malloc((size_t)nshots * nd * sizeof(double));
    i_rows = (int *)malloc((size_t)nshots * STF_ROW_I * sizeof(int));
    if ((d_rows == NULL) || (i_rows == NULL)) status = -2;
    for (s = 1; (status == 0) && (s <= nshots); ++s)
        stf_pack_row(s, d_rows + (size_t)(s - 1) * nd, i_rows + (size_t)(s - 1) * STF_ROW_I);
    if (groups > 1) {
        int failed = status != 0, any_failed = 0;
        if (MPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_MAX, DOMAIN_COMM) != MPI_SUCCESS)
            return exact_sh_abort_phase(DOMAIN_COMM, "SH-S3 output gather", -2);
        if (any_failed) { free(d_rows); free(i_rows); return -2; }
        if (MYID == 0) {
            d_all = (double *)malloc((size_t)groups * nshots * nd * sizeof(double));
            i_all = (int *)malloc((size_t)groups * nshots * STF_ROW_I * sizeof(int));
            if ((d_all == NULL) || (i_all == NULL))
                return exact_sh_abort_phase(DOMAIN_COMM, "SH-S3 output buffers", -2);
        }
        if ((MPI_Gather(d_rows, nshots * nd, MPI_DOUBLE, d_all, nshots * nd, MPI_DOUBLE,
                        0, DOMAIN_COMM) != MPI_SUCCESS) ||
                (MPI_Gather(i_rows, nshots * STF_ROW_I, MPI_INT, i_all,
                            nshots * STF_ROW_I, MPI_INT, 0, DOMAIN_COMM) != MPI_SUCCESS))
            return exact_sh_abort_phase(DOMAIN_COMM, "SH-S3 output gather", -2);
        if (MYID == 0)
            for (s = 1; s <= nshots; ++s) {
                int owner = (s - 1) % groups;
                memcpy(d_rows + (size_t)(s - 1) * nd,
                       d_all + ((size_t)owner * nshots + (s - 1)) * nd,
                       (size_t)nd * sizeof(double));
                memcpy(i_rows + (size_t)(s - 1) * STF_ROW_I,
                       i_all + ((size_t)owner * nshots + (s - 1)) * STF_ROW_I,
                       (size_t)STF_ROW_I * sizeof(int));
            }
        free(d_all); free(i_all);
    }
    if (MYID != 0) { free(d_rows); free(i_rows); return 0; }
    snprintf(name, sizeof(name), "%s_stage_%d_it_%d.stf", prefix, stage, iteration);
    if (status == 0) {
        row = (float *)malloc((size_t)stfs.nw * sizeof(float));
        fp = fopen(name, "wb");
        if ((row == NULL) || (fp == NULL)) status = -3;
    }
    for (s = 1; (status == 0) && (s <= nshots); ++s) {
        const double *d = d_rows + (size_t)(s - 1) * nd;
        const int *k = i_rows + (size_t)(s - 1) * STF_ROW_I;
        double vmax = 0.0, vnorm = 0.0;
        for (j = 0; j < stfs.nw; ++j) {
            double x = k[0] ? d[4 + j] : 0.0;
            row[j] = (float)x;
            if (fabs(x) > vmax) vmax = fabs(x);
            vnorm += x * x;
        }
        if (fwrite(row, sizeof(float), (size_t)stfs.nw, fp) != (size_t)stfs.nw) status = -3;
        /* data misfit and regularisation term separately, signal amplitude */
        printf("Exact SH STF: stage %d it %d shot %d D %e E %e eps %e max|v| %e |v| %e "
               "pcg_it %d relres %e\n",
               stage, iteration, s, d[1], d[2], d[0], vmax,
               sqrt(vnorm), k[1], d[3]);
    }
    if (fp != NULL && fclose(fp) != 0) status = -3;
    free(row);
    free(d_rows); free(i_rows);
    return status;
}

int visco_sh_exact_stf_max_iterations(void) {
    return stfs.max_iterations;
}

/* Data term D of the shot prepared last (identical on every rank). */
double visco_sh_exact_stf_shot_data_term(void) {
    return stfs.dterm_shot;
}

/* Estimation problem of INV_STF = 3 with offset limits or equal trace weights
 * (records 209-210), built from the problem p of Phi on the group root. */
struct stf_selection {
    double *w;          /* weights, 0 for a trace left out */
    float *d;           /* data of record 209, else NULL */
    double *data_norm;  /* |W d_i| of a used trace, 0 for a trace left out */
    int used;           /* traces with |W d_i| > 0 and |W g_i| > 0 */
    int weakest;        /* 1-based trace with the smallest |W d_i| / |W g_i| */
    double weakest_rel; /* its value over the median of the used traces */
};

static void selection_free(struct stf_selection *sel) {
    free(sel->w); free(sel->d); free(sel->data_norm);
    memset(sel, 0, sizeof(*sel));
}

static int compare_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Median of n >= 1 values; sorts them. */
static double median(double *x, int n) {
    qsort(x, (size_t)n, sizeof(double), compare_double);
    return (n % 2) ? x[n / 2] : 0.5 * (x[n / 2 - 1] + x[n / 2]);
}

/* |W x_i| over the samples of the objective (sample 1 is not one of them). */
static double weighted_norm(const double *w, const float *x, int nt) {
    double sum = 0.0;
    int n;
    for (n = 1; n < nt; ++n) {
        double y = w[n] * (double)x[n];
        sum += y * y;
    }
    return sqrt(sum);
}

/* offset[i]: binary32 offset of trace i (0-based).  Record 209: with
 * r_i = |W g_i| / |W d_i| the weights W/|W g_i| and the data r_i d_i give the
 * residual W (g_i * v)/|W g_i| - W d_i/|W d_i|.  Local status. */
static int selection_build(struct stf_selection *sel, const struct visco_sh_exact_stf_problem *p,
                           const float *offset, int normalise) {
    size_t size = (size_t)p->ntr * (size_t)p->nt;
    double *strength = (double *)malloc((size_t)p->ntr * sizeof(double));
    int i, n, status = 0;
    memset(sel, 0, sizeof(*sel));
    sel->w = (double *)calloc(size, sizeof(double));
    sel->data_norm = (double *)calloc((size_t)p->ntr, sizeof(double));
    if (normalise) sel->d = (float *)calloc(size, sizeof(float));
    if (!strength || !sel->w || !sel->data_norm || (normalise && !sel->d)) status = -2;
    for (i = 0; (status == 0) && (i < p->ntr); ++i) {
        double *w = sel->w + (size_t)i * p->nt, gn, dn;
        const float *g = p->g + (size_t)i * p->nt, *d = p->d + (size_t)i * p->nt;
        if (!visco_sh_exact_stf_offset_used(offset[i])) continue;
        for (n = 0; n < p->nt; ++n) w[n] = p->w ? p->w[(size_t)i * p->nt + n] : 1.0;
        gn = weighted_norm(w, g, p->nt);
        dn = weighted_norm(w, d, p->nt);
        if (!isfinite(gn) || !isfinite(dn)) { status = -6; break; }
        if ((gn > 0.0) && (dn > 0.0)) {
            double s = dn / gn;
            if ((sel->used == 0) || (s < sel->weakest_rel)) {
                sel->weakest = i + 1;
                sel->weakest_rel = s;
            }
            strength[sel->used++] = s;
            sel->data_norm[i] = dn;
        }
        if (!normalise) continue;
        if (sel->data_norm[i] > 0.0) {
            for (n = 0; n < p->nt; ++n) {
                w[n] /= gn;
                sel->d[(size_t)i * p->nt + n] = (float)((double)d[n] * (gn / dn));
            }
        } else {
            for (n = 0; n < p->nt; ++n) w[n] = 0.0;
        }
    }
    if ((status == 0) && (sel->used > 0)) sel->weakest_rel /= median(strength, sel->used);
    free(strength);
    if (status != 0) selection_free(sel);
    return status;
}

/* Record 209: median of |W d_i| / |W (g_i * v)| over the used traces. */
static int amplitude_factor(const struct stf_selection *sel,
                            const struct visco_sh_exact_stf_problem *p, const double *v,
                            double *factor) {
    float *zero = (float *)calloc((size_t)p->nt, sizeof(float));
    double *ratio = (double *)malloc((size_t)p->ntr * sizeof(double));
    int i, count = 0, status = (zero && ratio) ? 0 : -2;
    for (i = 0; (status == 0) && (i < p->ntr); ++i) {
        struct visco_sh_exact_stf_problem one = *p;
        double half = 0.0, unused;
        if (!(sel->data_norm[i] > 0.0)) continue;
        one.ntr = 1;
        one.g = p->g + (size_t)i * p->nt;
        one.w = p->w ? p->w + (size_t)i * p->nt : NULL;
        one.d = zero;                      /* data term = |W (g_i * v)|^2 / 2 */
        status = visco_sh_exact_stf_terms(&one, v, 0.0, &half, &unused);
        if ((status == 0) && (half > 0.0)) ratio[count++] = sel->data_norm[i] / sqrt(2.0 * half);
    }
    if ((status == 0) && (count > 0)) *factor = median(ratio, count);
    if ((status == 0) && ((count == 0) || !isfinite(*factor) || !(*factor > 0.0))) status = -6;
    free(zero); free(ratio);
    return status;
}

/* Source, observed data, weights and shot objective of one shot with an
 * estimated source signal.  Replaces the wavelet/filter/weights block of the
 * wrappers.  On return 0: acquisition->signals = B v (local sources),
 * sectionread = B d (global), *data_weight as SH-S2, *phi_shot = D + eps term.
 * Collective status. */
int visco_sh_exact_stf_prepare_shot(
        const struct visco_sh_exact_multi_shot_request *request, int ishot,
        int nshots, int nsrc_local, int nrec_local, int nrec_global,
        double **data_weight, double *phi_shot) {
    extern int MYID_SHOT, TIME_FILT, ORDER;
    extern float FC_START, FC_END;
    struct acq *acq = request->acquisition;
    float **section = request->legacy_fwi_seismogram->sectionread;
    int ns = request->ns, nw = stfs.nw, weighted = exact_sh_s2_weighted();
    size_t size = (size_t)(nrec_global > 0 ? nrec_global : 1) * (size_t)ns;
    float *g_loc = NULL, *g_glob = NULL, *d_glob = NULL;
    double *w_loc = NULL, *w_glob = NULL, *v = NULL;
    double head[4] = {0.0, 0.0, 0.0, 0.0};
    int status = 0, i, k, n;

    *data_weight = NULL;
    *phi_shot = 0.0;
    if ((stfs.mode == 0) || (ishot < 1) || (ishot > stfs.nshots) || (nshots != stfs.nshots))
        status = -1;
    status = exact_sh_collective_status(denise_sh_group_comm(), "SH-S3 stage state", status);
    if (status != 0) return status;

    /* impulse e_1, B on it and on the observed traces, weights.  The signal
     * matrix has the layout of wavelet() (freed by the wrappers); QUELLART,
     * SIGNAL_FILE and the amplitude column do not enter the source. */
    acq->signals = matrix(1, nsrc_local, 1, ns);
    for (k = 1; k <= nsrc_local; ++k) {
        for (n = 1; n <= ns; ++n) acq->signals[k][n] = 0.0f;
        acq->signals[k][1] = 1.0f;
    }
    inseis(ishot, section, nrec_global, ns, 2, request->iter);
    status = exact_sh_s2_filter_shot(acq->signals, nsrc_local, section, nrec_global, ns);
    if (status == 0)
        status = exact_sh_s2_shot_weights(acq, ishot, nrec_local, nrec_global, ns, data_weight);
    status = exact_sh_collective_status(denise_sh_group_comm(), "SH-S3 impulse source and data operators", status);
    if (status != 0) return status;

    /* impulse forward: receiver traces only */
    sh_visc(request->wave, request->pml, request->material, request->fwi,
            request->mpi, request->seismogram, request->legacy_fwi_seismogram,
            acq, request->hc, ishot, nshots, nsrc_local, ns, nrec_local,
            NULL, NULL, request->hin, request->dtinv_help, 2,
            request->request_send, request->request_receive);

    /* gather basis traces and weights to the group root (one owner per receiver) */
    g_loc = (float *)calloc(size, sizeof(float));
    if (weighted) w_loc = (double *)calloc(size, sizeof(double));
    v = (double *)calloc((size_t)nw, sizeof(double));
    if ((g_loc == NULL) || (weighted && (w_loc == NULL)) || (v == NULL)) status = -2;
    if ((status == 0) && (MYID_SHOT == 0)) {
        g_glob = (float *)calloc(size, sizeof(float));
        d_glob = (float *)malloc(size * sizeof(float));
        if (weighted) w_glob = (double *)calloc(size, sizeof(double));
        if ((g_glob == NULL) || (d_glob == NULL) || (weighted && (w_glob == NULL))) status = -2;
    }
    status = exact_sh_collective_status(denise_sh_group_comm(), "SH-S3 gather buffers", status);
    if (status != 0) goto done;
    for (i = 1; i <= nrec_local; ++i) {
        int gi = acq->recpos_loc[3][i];
        for (n = 1; n <= ns; ++n) {
            g_loc[(size_t)(gi - 1) * ns + (n - 1)] = request->seismogram->sectionvz[i][n];
            if (weighted)
                w_loc[(size_t)(gi - 1) * ns + (n - 1)] = (*data_weight)[(size_t)(i - 1) * ns + (n - 1)];
        }
    }
    if (MPI_Reduce(g_loc, g_glob, (int)size, MPI_FLOAT, MPI_SUM, 0, denise_sh_group_comm()) != MPI_SUCCESS ||
            (weighted && MPI_Reduce(w_loc, w_glob, (int)size, MPI_DOUBLE, MPI_SUM, 0,
                                    denise_sh_group_comm()) != MPI_SUCCESS)) {
        status = exact_sh_abort_phase(denise_sh_group_comm(), "SH-S3 gather", -2);
        goto done;
    }

    if (MYID_SHOT == 0) {
        struct visco_sh_exact_stf_problem p, pe;
        struct stf_selection sel;
        double dterm = 0.0, eterm = 0.0, relres = 0.0;
        extern float OFFSETC_STF, STF_OFFSET_MIN;
        extern int STF_TRACE_NORM;
        int iterations = 0, local = 0, kept, selection = visco_sh_exact_stf_selection_on();
        int normalise = (stfs.mode == 3) && (STF_TRACE_NORM == 1);
        int estimate = (stfs.mode != 3) || !stfs.fixed_set[ishot];
        memset(&sel, 0, sizeof(sel));
        for (i = 1; i <= nrec_global; ++i)
            for (n = 1; n <= ns; ++n)
                d_glob[(size_t)(i - 1) * ns + (n - 1)] = section[i][n];
        p.ntr = nrec_global; p.nt = ns; p.nw = nw;
        p.g = g_glob; p.d = d_glob; p.w = w_glob;
        pe = p;                       /* estimation problem */
        kept = nrec_global;
        if (estimate && (stfs.mode == 3) && ((OFFSETC_STF > 0.0f) || selection)) {
            /* INV_STF = 3: estimation from the traces with STF_OFFSET_MIN <=
             * offset < OFFSETC_STF (legacy stf.c; binary32 offset as legacy
             * calc_res), with record 209 every trace with the same weight;
             * Phi keeps every trace and the weights of Phi. */
            extern float DH;
            float *offset = (float *)malloc((size_t)nrec_global * sizeof(float));
            if (offset == NULL) local = -2;
            kept = 0;
            for (i = 1; (local == 0) && (i <= nrec_global); ++i) {
                float xr = (float)acq->recpos[1][i] * DH, yr = (float)acq->recpos[2][i] * DH;
                float dx = acq->srcpos[1][ishot] - xr, dy = acq->srcpos[2][ishot] - yr;
                offset[i - 1] = (float)sqrt((double)(dx * dx + dy * dy));
                kept += visco_sh_exact_stf_offset_used(offset[i - 1]);
            }
            if (local == 0) local = selection_build(&sel, &p, offset, normalise);
            free(offset);
            if (local == -6)
                fprintf(stderr, "Exact SH STF: stage %d shot %d: a trace of the source "
                        "estimation is not finite\n", stfs.stage, ishot);
            pe.w = sel.w;
            if (normalise) pe.d = sel.d;
            if (selection) kept = sel.used;
            if ((local == 0) && selection && (kept < VISCO_SH_EXACT_STF_MIN_TRACES)) {
                local = -5;
                fprintf(stderr, "Exact SH STF: stage %d shot %d: %d of %d traces left for the "
                        "source estimation, STF_TRACE_NORM and STF_OFFSET_MIN (records 209-210) "
                        "need at least %d (STF_OFFSET_MIN, OFFSETC_STF, OFFSET_MUTE, TIMEWIN, "
                        "SH_WINDOWS_FILE, traces without signal)\n", stfs.stage, ishot, kept,
                        nrec_global, VISCO_SH_EXACT_STF_MIN_TRACES);
            }
        }
        if ((local == 0) && (stfs.eps[ishot] < 0.0)) {
            double md = visco_sh_exact_stf_mean_diag(&pe);
            stfs.eps[ishot] = stfs.eps_rel * md;
            printf("Exact SH STF: stage %d shot %d eps %e traces %d of %d\n", stfs.stage, ishot,
                   stfs.eps[ishot], kept, nrec_global);
            if (!(stfs.eps[ishot] > 0.0) || !isfinite(stfs.eps[ishot])) {
                local = -5;
                fprintf(stderr, "Exact SH STF: stage %d shot %d: no trace (or no weight) "
                        "left for the source estimation (OFFSETC_STF, OFFSET_MUTE, "
                        "TIMEWIN, SH_WINDOWS_FILE); eps = %e\n", stfs.stage, ishot, stfs.eps[ishot]);
            }
        }
        if ((local == 0) && !estimate) {
            memcpy(v, stfs.v_fixed + (size_t)ishot * nw, (size_t)nw * sizeof(double));
        } else if (local == 0) {
            local = visco_sh_exact_stf_solve(&pe, stfs.eps[ishot], STF_TOL, STF_MAXIT, v,
                                             &iterations, &relres);
            if (local != 0)
                fprintf(stderr, "Exact SH STF: stage %d shot %d estimation failed "
                        "(status %d, iterations %d, relative residual %e)\n",
                        stfs.stage, ishot, local, iterations, relres);
            if ((local == 0) && normalise) {
                local = amplitude_factor(&sel, &p, v, &stfs.scale[ishot]);
                if (local == 0)
                    for (n = 0; n < nw; ++n) v[n] *= stfs.scale[ishot];
                else
                    fprintf(stderr, "Exact SH STF: stage %d shot %d: no amplitude for the "
                            "estimated signal (status %d)\n", stfs.stage, ishot, local);
            }
            if ((local == 0) && selection)
                printf("Exact SH STF: stage %d shot %d STF_TRACE_NORM %d STF_OFFSET_MIN %g "
                       "weakest trace %d strength/median %e amplitude factor %e\n", stfs.stage,
                       ishot, normalise, STF_OFFSET_MIN, sel.weakest, sel.weakest_rel,
                       stfs.scale[ishot]);
            if ((local == 0) && (stfs.mode == 3)) {
                memcpy(stfs.v_fixed + (size_t)ishot * nw, v, (size_t)nw * sizeof(double));
                stfs.fixed_set[ishot] = 1;
            }
            if (iterations > stfs.max_iterations) stfs.max_iterations = iterations;
        }
        if (local == 0)
            local = visco_sh_exact_stf_terms(&p, v, stfs.eps[ishot], &dterm, &eterm);
        if (local == 0) {
            /* record 209: eps belongs to the problem before the amplitude factor */
            eterm /= stfs.scale[ishot] * stfs.scale[ishot];
            memcpy(stfs.v_last + (size_t)ishot * nw, v, (size_t)nw * sizeof(double));
            stfs.last_set[ishot] = 1;
            stfs.d_last[ishot] = dterm;
            stfs.e_last[ishot] = eterm;
            stfs.res_last[ishot] = relres;
            stfs.it_last[ishot] = iterations;
        }
        head[0] = (double)local; head[1] = dterm; head[2] = eterm; head[3] = (double)iterations;
        selection_free(&sel);
    }
    if ((MPI_Bcast(head, 4, MPI_DOUBLE, 0, denise_sh_group_comm()) != MPI_SUCCESS) ||
            (MPI_Bcast(v, nw, MPI_DOUBLE, 0, denise_sh_group_comm()) != MPI_SUCCESS)) {
        status = exact_sh_abort_phase(denise_sh_group_comm(), "SH-S3 broadcast", -2);
        goto done;
    }
    status = (int)head[0];
    if (status != 0) goto done;     /* identical on every rank */

    /* forward source B v */
    for (k = 1; k <= nsrc_local; ++k) {
        for (n = 1; n <= ns; ++n) acq->signals[k][n] = 0.0f;
        for (n = 1; n <= nw; ++n) acq->signals[k][n] = (float)v[n - 1];
    }
    if ((TIME_FILT == 1) && (nsrc_local > 0))
        apply_tdfilt(acq->signals, nsrc_local, ns, ORDER, FC_END, FC_START);
    *phi_shot = head[1] + head[2];
    stfs.dterm_shot = head[1];

done:
    free(g_loc); free(w_loc); free(v);
    free(g_glob); free(d_glob); free(w_glob);
    return status;
}
