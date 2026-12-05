/* PSV-P-3c: per-shot source time function estimation in the exact
 * viscoelastic P/SV FWI (INV_STF 1 and 3).
 *
 * Per shot: impulse source e_first (see below) through the stage filter B, impulse
 * forward (psv mode 2, the forward of the line-search trials: receiver traces
 * only), gather of the vx and vy basis traces to MYID_SHOT 0, observed data B d
 * and the weights W of the objective there (P-3b data operator), estimation
 * with the unchanged SH-S3 estimator (src/SH/visco_sh_exact_stf.c), vx and vy
 * stacked as 2 * ntr_glob traces with one common signal v, broadcast of v in
 * the shot group, and the forward source B v.
 *
 * Support (owner decision 2026-12-05): v lives on samples first..N_w with
 * first = 1 for the forces (types 2-4, injected directly) and first = 2 for
 * the explosion (type 1): psource injects the centred time derivative
 * (s[n+1] - s[n-1])/DT, so sample 1 would need a step 0 that the program does
 * not compute; v(1) = 0 there.  The basis is the impulse response to
 * B e_first, so g * v equals the forward of B v on samples 1..NT-1.
 *
 * The shot objective is
 * D(v) + eps/2 |v|^2.  Per stage: eps of every shot (frozen at its first
 * evaluation) and, for INV_STF = 3, the fixed signal of every shot.
 * Contract: docs/psv_p3c_stf.md. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fd.h"

#define STF_TOL 1.0e-11
#define STF_MAXIT 5000
#define STF_CHECK_WARN 1.0e-3   /* runtime check D_forward vs D_estimator */

static struct {
    int stage, mode, nshots, nw;
    double eps_rel;
    float offsetc;      /* OFFSETC_STF of the stage (INV_STF = 3), 0 = off */
    double *eps;        /* [nshots+1], < 0: not yet set in this stage */
    double *v_fixed;    /* [(nshots+1)*nw], INV_STF = 3 */
    int *fixed_set;     /* [nshots+1] */
    double *v_last;     /* [(nshots+1)*nw], last signal per shot (output) */
    int *last_set;
    double *d_last, *e_last, *res_last;   /* [nshots+1] D, eps term, relres */
    int *it_last;                         /* [nshots+1] PCG iterations (0: fixed) */
    double dterm_shot, eterm_shot;        /* D and eps term of the last prepared shot, every rank */
} stfp;

static void stf_free(void) {
    free(stfp.eps); free(stfp.v_fixed); free(stfp.fixed_set);
    free(stfp.v_last); free(stfp.last_set);
    free(stfp.d_last); free(stfp.e_last); free(stfp.res_last); free(stfp.it_last);
    memset(&stfp, 0, sizeof(stfp));
}

int visco_psv_exact_stf_active(void) {
    return stfp.mode != 0;
}

static int cuda_backend_requested(void) {
    const char *selector = getenv("DENISE_PSV_BACKEND");
    return selector != NULL && strcmp(selector, "cuda") == 0;
}

/* Stage start, every rank, after the stage's workflow row was read and the
 * exact path was validated.  Rejects invalid controls with err() (identical
 * input on every rank). */
void visco_psv_exact_stf_stage_begin(int stage, int nshots, float **srcpos) {
    extern int INV_STF, QUELLART, MYID, TIME_FILT;
    extern float EPS_STF, OFFSETC_STF, STF_LENGTH, TIME;
    int s;
    stf_free();
    if (INV_STF == 0) return;
    if (INV_STF != 1 && INV_STF != 3)
        err(" Exact visco PSV FWI: INV_STF must be 0, 1 or 3 (PSV-P-3c; INV_STF 2 is rejected). ");
    if (!visco_sh_exact_stf_config_valid())
        err(" Exact visco PSV FWI: INV_STF != 0 requires EPS_STF > 0, OFFSETC_STF >= 0 (finite), OFFSETC_STF = 0 with INV_STF = 1, NORMALIZE = 0 and STF_LENGTH (record 134) of at least one sample. ");
    if (nshots < 1)
        err(" Exact visco PSV FWI: INV_STF != 0 needs at least one shot. ");
    if (visco_sh_exact_stf_nw() < 2)
        for (s = 1; s <= nshots; ++s)
            if ((int)srcpos[8][s] == 1)
                err(" Exact visco PSV FWI: INV_STF != 0 with an explosion needs STF_LENGTH (record 134) of at least two samples (sample 1 is fixed to 0). ");
    for (s = 1; s <= nshots; ++s) {
        int type = (int)srcpos[8][s];
        if (type < 1 || type > 4)
            err(" Exact visco PSV FWI: INV_STF != 0 is defined for source types 1-4 only (explosion and forces). ");
        if (type != 1 && cuda_backend_requested())
            err(" Exact visco PSV FWI: INV_STF != 0 on CUDA supports source type 1 (explosion) only. ");
    }
    stfp.stage = stage;
    stfp.mode = INV_STF;
    stfp.nshots = nshots;
    stfp.nw = visco_sh_exact_stf_nw();
    stfp.eps_rel = (double)EPS_STF;
    stfp.offsetc = (INV_STF == 3) ? OFFSETC_STF : 0.0f;
    stfp.eps = (double *)malloc((size_t)(nshots + 1) * sizeof(double));
    stfp.fixed_set = (int *)calloc((size_t)(nshots + 1), sizeof(int));
    stfp.last_set = (int *)calloc((size_t)(nshots + 1), sizeof(int));
    stfp.v_fixed = (double *)calloc((size_t)(nshots + 1) * stfp.nw, sizeof(double));
    stfp.v_last = (double *)calloc((size_t)(nshots + 1) * stfp.nw, sizeof(double));
    stfp.d_last = (double *)calloc((size_t)(nshots + 1), sizeof(double));
    stfp.e_last = (double *)calloc((size_t)(nshots + 1), sizeof(double));
    stfp.res_last = (double *)calloc((size_t)(nshots + 1), sizeof(double));
    stfp.it_last = (int *)calloc((size_t)(nshots + 1), sizeof(int));
    if (!stfp.eps || !stfp.fixed_set || !stfp.last_set || !stfp.v_fixed || !stfp.v_last ||
            !stfp.d_last || !stfp.e_last || !stfp.res_last || !stfp.it_last)
        err(" Exact visco PSV FWI: out of memory (source estimation state). ");
    for (s = 0; s <= nshots; ++s) stfp.eps[s] = -1.0;
    if (MYID == 0) {
        printf("Exact PSV STF: stage %d INV_STF %d STF_LENGTH %e N_w %d EPS_STF %e "
               "OFFSETC_STF %e (QUELLART %d not used for the source)\n", stage, INV_STF,
               STF_LENGTH < 0.0f ? 0.5f * TIME : STF_LENGTH, stfp.nw, EPS_STF,
               stfp.offsetc, QUELLART);
        /* Review H3: unfiltered explosion stages are biased by eps (about 2 %
         * of the signal at EPS_STF 1e-3, docs/psv_p3c_stf.md); warning only. */
        if (!TIME_FILT && EPS_STF > 1.0e-4f) {
            int explosion = 0;
            for (s = 1; s <= nshots; ++s) explosion |= ((int)srcpos[8][s] == 1);
            if (explosion)
                printf("Exact PSV STF: WARNING stage %d is unfiltered (TIME_FILT 0) with an "
                       "explosion and EPS_STF %e > 1e-4; the estimated signal is damped in its "
                       "band (about 2 %% at 1e-3), see docs/psv_p3c_stf.md\n", stage, EPS_STF);
        }
    }
}

/* Source, estimation and shot objective of one shot (every rank of the shot
 * group).  Replaces wavelet() and the source filter of the exact path.  On
 * return acq->signals = B v (local sources, layout of wavelet()), and the
 * return value is Phi_s = D(v) + eps/2 |v|^2 (identical on every rank). */
double visco_psv_exact_stf_prepare_shot(struct wavePSV *wave, struct wavePSV_PML *pml,
        struct matPSV *mat, struct fwiPSV *fwi, struct mpiPSV *mpi,
        struct seisPSV *seis, struct seisPSVfwi *seisfwi, struct acq *acq,
        float *hc, int ishot, int nshots, int nsrc_loc, int ns, int ntr,
        int ntr_glob, int nsrc_glob, float **Ws, float **Wr, int hin,
        int *DTINV_help, int iter, MPI_Request *req_send, MPI_Request *req_rec) {
    extern int MYID_SHOT, TIME_FILT, ORDER, NT;
    extern float FC, FC_START, DH;
    extern MPI_Comm SHOT_COMM;
    int nw = stfp.nw, ntr2 = 2 * ntr_glob, i, k, n, status = 0;
    /* first sample of the support: 2 for the explosion, 1 for the forces */
    int first = ((int)acq->srcpos[8][ishot] == 1) ? 2 : 1, nu = nw - first + 1;
    size_t size = (size_t)(ntr2 > 0 ? ntr2 : 1) * (size_t)ns;
    float *g_loc = NULL, *g_glob = NULL, *bd = NULL;
    double *w = NULL, *v = NULL, head[4] = {0.0, 0.0, 0.0, 0.0};

    if (stfp.mode == 0 || ishot < 1 || ishot > stfp.nshots || ntr_glob < 1 || nw > ns || nu < 1)
        err(" Exact visco PSV STF: shot outside the stage state or no receivers. ");

    /* impulse e_first through the stage filter; QUELLART, SIGNAL_FILE and
     * the amplitude column do not enter the source */
    acq->signals = fmatrix(1, nsrc_loc, 1, NT);
    for (k = 1; k <= nsrc_loc; ++k) {
        for (n = 1; n <= NT; ++n) acq->signals[k][n] = 0.0f;
        acq->signals[k][first] = 1.0f;
    }
    if (TIME_FILT) apply_tdfilt(acq->signals, nsrc_loc, ns, ORDER, FC, FC_START);

    /* impulse forward: receiver traces only (the forward of the trials) */
    psv(wave, pml, mat, fwi, mpi, seis, seisfwi, acq, hc, ishot, nshots, nsrc_loc,
        ns, ntr, Ws, Wr, hin, DTINV_help, 2, req_send, req_rec);

    /* gather the basis traces to the group root (one owner per receiver) */
    g_loc = (float *)calloc(size, sizeof(float));
    v = (double *)calloc((size_t)nw, sizeof(double));
    if (MYID_SHOT == 0) {
        g_glob = (float *)calloc(size, sizeof(float));
        bd = (float *)malloc(size * sizeof(float));
        w = (double *)malloc(size * sizeof(double));
    }
    if (!g_loc || !v || (MYID_SHOT == 0 && (!g_glob || !bd || !w)))
        err(" Exact visco PSV STF: out of memory (basis traces). ");
    for (i = 1; i <= ntr; ++i) {
        int gi = acq->recpos_loc[3][i];
        for (n = 1; n <= ns; ++n) {
            g_loc[(size_t)(gi - 1) * ns + (n - 1)] = seis->sectionvx[i][n];
            g_loc[((size_t)ntr_glob + (gi - 1)) * ns + (n - 1)] = seis->sectionvy[i][n];
        }
    }
    if (MPI_Reduce(g_loc, g_glob, (int)size, MPI_FLOAT, MPI_SUM, 0, SHOT_COMM) != MPI_SUCCESS)
        err(" Exact visco PSV STF: gather of the basis traces failed. ");

    if (MYID_SHOT == 0) {
        struct visco_sh_exact_stf_problem p, pe;
        double dterm = 0.0, eterm = 0.0, relres = 0.0, *w_est = NULL;
        int iterations = 0, local = 0, kept = ntr_glob;
        visco_psv_exact_selection_operator(seisfwi, acq->recpos, ntr_glob, nsrc_glob,
                                           acq->srcpos, ishot, ns, iter, bd, w);
        double *vu = v + (first - 1);     /* unknowns: samples first..nw */
        p.ntr = ntr2; p.nt = ns; p.nw = nu;
        p.g = g_glob; p.d = bd; p.w = w;
        pe = p;
        if (stfp.offsetc > 0.0f) {
            /* INV_STF = 3 with OFFSETC_STF: estimation from the receivers with
             * offset < OFFSETC_STF only, both components (binary32 offset as
             * legacy calc_res); Phi keeps every trace and the weights of Phi. */
            w_est = (double *)malloc(size * sizeof(double));
            if (w_est == NULL) local = -2;
            kept = 0;
            for (i = 1; (local == 0) && (i <= ntr_glob); ++i) {
                float xr = (float)acq->recpos[1][i] * DH, yr = (float)acq->recpos[2][i] * DH;
                float dx = acq->srcpos[1][ishot] - xr, dy = acq->srcpos[2][ishot] - yr;
                float offset = (float)sqrt((double)(dx * dx + dy * dy));
                int use = offset < stfp.offsetc;
                kept += use;
                for (n = 0; n < ns; ++n) {
                    size_t a = (size_t)(i - 1) * ns + n, b = ((size_t)ntr_glob + (i - 1)) * ns + n;
                    w_est[a] = use ? w[a] : 0.0;
                    w_est[b] = use ? w[b] : 0.0;
                }
            }
            pe.w = w_est;
        }
        if ((local == 0) && (stfp.eps[ishot] < 0.0)) {
            stfp.eps[ishot] = stfp.eps_rel * visco_sh_exact_stf_mean_diag(&pe);
            printf("Exact PSV STF: stage %d shot %d eps %e receivers %d of %d support %d..%d\n",
                   stfp.stage, ishot, stfp.eps[ishot], kept, ntr_glob, first, nw);
            if (!(stfp.eps[ishot] > 0.0) || !isfinite(stfp.eps[ishot])) {
                local = -5;
                fprintf(stderr, "Exact PSV STF: stage %d shot %d: no trace (or no weight) "
                        "left for the source estimation (OFFSETC_STF, OFFSET_MUTE, TRKILL, "
                        "TIMEWIN); eps = %e\n", stfp.stage, ishot, stfp.eps[ishot]);
            }
        }
        if ((local == 0) && (stfp.mode == 3) && stfp.fixed_set[ishot]) {
            memcpy(v, stfp.v_fixed + (size_t)ishot * nw, (size_t)nw * sizeof(double));
        } else if (local == 0) {
            local = visco_sh_exact_stf_solve(&pe, stfp.eps[ishot], STF_TOL, STF_MAXIT, vu,
                                             &iterations, &relres);
            if (local != 0)
                fprintf(stderr, "Exact PSV STF: stage %d shot %d estimation failed "
                        "(status %d, iterations %d, relative residual %e)\n",
                        stfp.stage, ishot, local, iterations, relres);
            if ((local == 0) && (stfp.mode == 3)) {
                memcpy(stfp.v_fixed + (size_t)ishot * nw, v, (size_t)nw * sizeof(double));
                stfp.fixed_set[ishot] = 1;
            }
        }
        if (local == 0)
            local = visco_sh_exact_stf_terms(&p, vu, stfp.eps[ishot], &dterm, &eterm);
        if (local == 0) {
            memcpy(stfp.v_last + (size_t)ishot * nw, v, (size_t)nw * sizeof(double));
            stfp.last_set[ishot] = 1;
            stfp.d_last[ishot] = dterm;
            stfp.e_last[ishot] = eterm;
            stfp.res_last[ishot] = relres;
            stfp.it_last[ishot] = iterations;
        }
        head[0] = (double)local; head[1] = dterm; head[2] = eterm; head[3] = (double)iterations;
        free(w_est);
    }
    if ((MPI_Bcast(head, 4, MPI_DOUBLE, 0, SHOT_COMM) != MPI_SUCCESS) ||
            (MPI_Bcast(v, nw, MPI_DOUBLE, 0, SHOT_COMM) != MPI_SUCCESS))
        err(" Exact visco PSV STF: broadcast of the source signal failed. ");
    status = (int)head[0];
    if (status != 0)
        err(" Exact visco PSV STF: source estimation failed (see the message of MYID 0). ");

    /* forward source B v */
    for (k = 1; k <= nsrc_loc; ++k) {
        for (n = 1; n <= NT; ++n) acq->signals[k][n] = 0.0f;
        for (n = 1; n <= nw; ++n) acq->signals[k][n] = (float)v[n - 1];
    }
    if (TIME_FILT) apply_tdfilt(acq->signals, nsrc_loc, ns, ORDER, FC, FC_START);
    stfp.dterm_shot = head[1];
    stfp.eterm_shot = head[2];

    free(g_loc); free(v); free(g_glob); free(bd); free(w);
    return head[1] + head[2];
}

/* Runtime check of s = g * v in a gradient evaluation: D of the true forward
 * with B v against D of the estimator (MYID 0 prints). */
void visco_psv_exact_stf_check_forward(int ishot, double d_forward) {
    extern int MYID;
    double d = stfp.dterm_shot, phi = stfp.dterm_shot + stfp.eterm_shot, rel, rel_phi;
    if (stfp.mode == 0 || MYID != 0) return;
    rel = (d != 0.0) ? fabs(d_forward - d) / fabs(d) : fabs(d_forward);
    printf("Exact PSV STF: shot %d D_forward %e D_estimator %e rel %e\n", ishot,
           d_forward, d, rel);
    /* Review H2: a mismatch means g * v is not the forward of B v, so the
     * gradient (forward) and Phi (estimator) disagree; warning, no abort.
     * Measured against the shot objective Phi_s = D + E: at a near-perfect
     * fit D is binary32 rounding noise and rel alone is not meaningful. */
    rel_phi = (phi != 0.0) ? fabs(d_forward - d) / fabs(phi) : fabs(d_forward);
    if (!(rel_phi <= STF_CHECK_WARN))
        printf("Exact PSV STF: WARNING shot %d runtime check |D_forward - D_estimator| / "
               "Phi_s %e > %e: the convolution model g * v does not match the forward of "
               "B v\n", ishot, rel_phi, STF_CHECK_WARN);
}

/* MYID 0 writes <prefix>_stage_<s>_it_<k>.stf (nshots rows of N_w binary32,
 * the signals before the stage filter) and one log line per shot. */
void visco_psv_exact_stf_write(const char *prefix, int stage, int iteration) {
    extern int MYID;
    char name[STRING_SIZE + 64];
    FILE *fp;
    float *row;
    int s, j, ok = 1;
    if (stfp.mode == 0 || MYID != 0) return;
    snprintf(name, sizeof(name), "%s_stage_%d_it_%d.stf", prefix, stage, iteration);
    row = (float *)malloc((size_t)stfp.nw * sizeof(float));
    fp = fopen(name, "wb");
    if (row == NULL || fp == NULL) err(" Exact visco PSV STF: cannot write the .stf output. ");
    for (s = 1; s <= stfp.nshots; ++s) {
        const double *v = stfp.v_last + (size_t)s * stfp.nw;
        double vmax = 0.0, vnorm = 0.0;
        for (j = 0; j < stfp.nw; ++j) {
            double x = stfp.last_set[s] ? v[j] : 0.0;
            row[j] = (float)x;
            if (fabs(x) > vmax) vmax = fabs(x);
            vnorm += x * x;
        }
        if (fwrite(row, sizeof(float), (size_t)stfp.nw, fp) != (size_t)stfp.nw) ok = 0;
        printf("Exact PSV STF: stage %d it %d shot %d D %e E %e eps %e max|v| %e |v| %e "
               "pcg_it %d relres %e\n", stage, iteration, s, stfp.d_last[s], stfp.e_last[s],
               stfp.eps[s], vmax, sqrt(vnorm), stfp.it_last[s], stfp.res_last[s]);
    }
    if (fclose(fp) != 0) ok = 0;
    free(row);
    if (!ok) err(" Exact visco PSV STF: writing the .stf output failed. ");
}
