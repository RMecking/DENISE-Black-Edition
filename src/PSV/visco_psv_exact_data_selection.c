/* PSV-P-3b: data selection of the exact viscoelastic P/SV objective.
 *
 *   Phi(m) = 1/2 sum_shot sum_{c=vx,vy} sum_trace sum_k (W (u - B d))^2,
 *   W(trace, k) = a(trace) * w_T(trace, k) * m(trace) * m_k(k)
 *
 * B is the unchanged stage filter on source signal and observed data.
 * w_T is the time window around the first-arrival pick (TIMEWIN = 1, SH-S2
 * form), m the 0/1 trace mask from OFFSET_MUTE and TRKILL, m_k removes
 * physical sample 1 (never injected by the exact transpose) and, with
 * TIME_FILT = 1, sample NT.  a is the fixed amplitude weight (record 171):
 *   1  G1: a = 1 / max(||m w_T m_k B d||, eps * max_trace ||...||), the norm
 *          over vx and vy of the trace together (record 172 = eps);
 *   2  G2: a = (max(offset, x_ref) / x_ref)^p (records 173 = p, 174 = x_ref).
 * a depends on observed data and geometry only, never on the model, so the
 * data operator is linear and diagonal: the adjoint source is W^2 r and the
 * gradient of Phi stays exact.  Owner decision 2026-12-03.
 * Contract: docs/psv_p3b_data_selection.md.
 *
 * Every rank evaluates the weights of all global traces of the shot from
 * the global observed traces it already holds, so the weights are identical
 * on every domain decomposition and need no communication. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "fd.h"

extern int TIMEWIN, OFFSET_MUTE, TRKILL, NORMALIZE, TIME_FILT, ORDER, MYID;
extern int DATA_WEIGHT;
extern float DATA_WEIGHT_EPS, DATA_WEIGHT_POWER, DATA_WEIGHT_REF;
extern float DT, DH, OFFSETC, GAMMA, TWLENGTH_MINUS, TWLENGTH_PLUS, FC, FC_START;
extern char TRKILL_FILE[STRING_SIZE], PICKS_FILE[STRING_SIZE];

int visco_psv_exact_data_selection_active(void) {
    return TIMEWIN != 0 || OFFSET_MUTE != 0 || TRKILL != 0 || DATA_WEIGHT != 0;
}

/* Range checks of the stage settings; err() on every rank (identical input). */
void visco_psv_exact_data_selection_check(void) {
    if (NORMALIZE != 0)
        err(" Exact visco PSV FWI: NORMALIZE must be 0 (model-dependent trace normalisation is not part of the exact objective; use record 171 DATA_WEIGHT=1). ");
    if (TIMEWIN != 0 && TIMEWIN != 1)
        err(" Exact visco PSV FWI: TIMEWIN must be 0 or 1 (TIMEWIN 2-5 are rejected; a constant window is a pick file with equal times). ");
    if (OFFSET_MUTE < 0 || OFFSET_MUTE > 2)
        err(" Exact visco PSV FWI: OFFSET_MUTE must be 0, 1 or 2. ");
    if (TRKILL != 0 && TRKILL != 1)
        err(" Exact visco PSV FWI: TRKILL must be 0 or 1. ");
    if (TIMEWIN == 1 && (!isfinite(GAMMA) || !isfinite(TWLENGTH_MINUS) ||
        !isfinite(TWLENGTH_PLUS) || GAMMA < 0.0f || TWLENGTH_MINUS < 0.0f ||
        TWLENGTH_PLUS < 0.0f))
        err(" Exact visco PSV FWI: TIMEWIN=1 requires finite GAMMA, TWIN- and TWIN+ >= 0. ");
    if (OFFSET_MUTE != 0 && (!isfinite(OFFSETC) || OFFSETC <= 0.0f))
        err(" Exact visco PSV FWI: OFFSET_MUTE requires OFFSETC > 0. ");
    if (DATA_WEIGHT < 0 || DATA_WEIGHT > 2)
        err(" Exact visco PSV FWI: record 171 DATA_WEIGHT must be 0, 1 or 2. ");
    if (DATA_WEIGHT == 1 && (!isfinite(DATA_WEIGHT_EPS) ||
        DATA_WEIGHT_EPS <= 0.0f || DATA_WEIGHT_EPS > 1.0f))
        err(" Exact visco PSV FWI: DATA_WEIGHT=1 requires 0 < DATA_WEIGHT_EPS (record 172) <= 1. ");
    if (DATA_WEIGHT == 2 && (!isfinite(DATA_WEIGHT_POWER) ||
        !isfinite(DATA_WEIGHT_REF) || DATA_WEIGHT_REF <= 0.0f ||
        fabsf(DATA_WEIGHT_POWER) > 4.0f))
        err(" Exact visco PSV FWI: DATA_WEIGHT=2 requires DATA_WEIGHT_REF (record 174) > 0 and |DATA_WEIGHT_POWER| (record 173) <= 4. ");
}

/* Offset as legacy calc_res (binary32), so that ties at OFFSETC agree. */
static float trace_offset(int **recpos, int global, float **srcpos, int ishot) {
    float xr = recpos[1][global] * DH, yr = recpos[2][global] * DH;
    float xs = srcpos[1][ishot], ys = srcpos[2][ishot];
    return sqrt(((xs - xr) * (xs - xr)) + ((ys - yr) * (ys - yr)));
}

static int offset_muted(float offset) {
    return (OFFSET_MUTE == 1 && offset >= OFFSETC) ||
           (OFFSET_MUTE == 2 && offset <= OFFSETC);
}

/* TRKILL_FILE: nsrc_glob rows of ntr_glob integers, 1 removes the trace of
 * that shot (both components, every stage), 0 keeps it. */
static void read_kill_row(int ishot, int nsrc_glob, int ntr_glob, int *kill) {
    FILE *fp = fopen(TRKILL_FILE, "r");
    int i, j, value;
    if (fp == NULL) err(" Exact visco PSV FWI: TRKILL_FILE could not be opened. ");
    for (i = 1; i <= nsrc_glob; i++)
        for (j = 1; j <= ntr_glob; j++) {
            if (fscanf(fp, "%d", &value) != 1 || (value != 0 && value != 1)) {
                fclose(fp);
                err(" Exact visco PSV FWI: TRKILL_FILE needs NSRC x NTR values 0 or 1. ");
            }
            if (i == ishot) kill[j] = value;
        }
    fclose(fp);
}

/* PICKS_FILE<ishot>.dat: one first-arrival time (s) per global receiver.
 * Also used by psv_topo_c1_select.c, as is the weight below. */
void visco_psv_exact_read_picks(int ishot, int ntr_glob, double *picks) {
    char name[STRING_SIZE + 32];
    FILE *fp;
    int i;
    float value;
    snprintf(name, sizeof(name), "%s%i.dat", PICKS_FILE, ishot);
    fp = fopen(name, "r");
    if (fp == NULL) err(" Exact visco PSV FWI: pick file PICKS_FILE<shot>.dat could not be opened. ");
    for (i = 1; i <= ntr_glob; i++) {
        if (fscanf(fp, "%f", &value) != 1 || !isfinite(value)) {
            fclose(fp);
            err(" Exact visco PSV FWI: pick file holds fewer finite values than receivers. ");
        }
        picks[i] = (double)value;
    }
    fclose(fp);
}

/* w_T * m_k at physical sample k (1..ns) for pick p. */
double visco_psv_exact_sample_weight(int k, int ns, double p) {
    double w = 1.0;
    if (k == 1 || (TIME_FILT && k == ns)) return 0.0;
    if (TIMEWIN == 1) {
        double t = (double)k * (double)DT;
        double t_lo = p - (double)TWLENGTH_MINUS, t_hi = p + (double)TWLENGTH_PLUS;
        double d = 0.0;
        if (t > t_hi) d = t - t_hi;
        else if (t < t_lo) d = t - t_lo;
        if (d != 0.0) w = exp(-(double)GAMMA * d * d);
    }
    return w;
}

static void read_component(struct seisPSVfwi *fwi, int ishot, int ntr_glob,
                           int ns, int component, int iter) {
    inseis(ishot, fwi->sectionread, ntr_glob, ns, component, iter);
    if (TIME_FILT) apply_tdfilt(fwi->sectionread, ntr_glob, ns, ORDER, FC, FC_START);
}

/* Adds sum_k (w_T m_k d)^2 of every kept global trace (G1 norms). */
static void accumulate_norm2(float **read, int ntr_glob, int ns,
                             const int *kept, const double *picks, double *norm2) {
    int i, k;
    if (DATA_WEIGHT == 1 && norm2 != NULL)
        for (i = 1; i <= ntr_glob; i++) {
            if (!kept[i]) continue;
            for (k = 1; k <= ns; k++) {
                double v = visco_psv_exact_sample_weight(k, ns, picks[i]) * (double)read[i][k];
                norm2[i] += v * v;
            }
        }
}

/* Adds the G1 norms and copies the local traces into data. */
static void absorb_component(struct seisPSVfwi *fwi, float **data, int ntr,
                             int ntr_glob, int ns, int **recpos_loc,
                             const int *kept, const double *picks, double *norm2) {
    int i, k;
    accumulate_norm2(fwi->sectionread, ntr_glob, ns, kept, picks, norm2);
    for (i = 1; i <= ntr; i++)
        for (k = 1; k <= ns; k++)
            data[i][k] = fwi->sectionread[recpos_loc[3][i]][k];
}

/* Weighted residual of one component: sectiondiff holds W^2 r reversed in
 * time (index ns-k+1 is physical sample k, as calc_res), L2 += 1/2 (W r)^2.
 * A weight that overflows the binary32 adjoint source (or J) is rejected. */
static double weighted_residual(float **data, float **synthetic, float **diff,
                                int ntr, int ns, int **recpos_loc,
                                const double *trace_weight, const double *picks,
                                int swstestshot, double L2) {
    int i, k, finite = 1;
    for (i = 1; i <= ntr; i++) {
        int g = recpos_loc[3][i];
        for (k = 1; k <= ns; k++) {
            float r = synthetic[i][k] - data[i][k];
            double w = trace_weight[g] * visco_psv_exact_sample_weight(k, ns, picks[g]);
            double wr = w * (double)r;
            float source = (float)(w * wr);
            finite &= isfinite(source) && isfinite(wr * wr);
            diff[i][ns - k + 1] = source;
            if (swstestshot == 1) L2 += 0.5 * wr * wr;
        }
    }
    if (!finite || !isfinite(L2))
        err(" Exact visco PSV FWI: the weighted residual W^2 r is not finite in binary32 (record 171-174 weight too large). ");
    return L2;
}

/* Weights of one stage (proposal section 4: computed once per stage).  The
 * entry of a shot is filled at its first evaluation in the stage from the
 * observed data and geometry and reused by every later evaluation (base
 * and line-search trials) of that stage; visco_psv_exact_data_selection_stage
 * discards all entries at each stage start. */
struct selection_entry {
    int ntr_glob;
    int *kept;
    double *picks, *trace_weight;
};
static struct selection_entry *selection_cache = NULL;
static int selection_cache_nsrc = 0;

static void selection_cache_clear(void) {
    int n;
    for (n = 0; n < selection_cache_nsrc; n++) {
        struct selection_entry *e = &selection_cache[n];
        if (e->ntr_glob > 0) {
            free_ivector(e->kept, 1, e->ntr_glob);
            free_dvector(e->picks, 1, e->ntr_glob);
            free_dvector(e->trace_weight, 1, e->ntr_glob);
        }
    }
    free(selection_cache);
    selection_cache = NULL;
    selection_cache_nsrc = 0;
}

/* Cache entry of a shot.  On the first call of the shot in the stage the
 * masks, picks and the G2 (or unit) trace weights are computed, *fill is set
 * and *norm2 holds zeroed G1 norms that the caller accumulates from the
 * observed data and passes to finish_trace_weights. */
static struct selection_entry *shot_entry(int **recpos, int ntr_glob,
        int nsrc_glob, float **srcpos, int ishot, int *fill, double **norm2,
        int *nkept) {
    struct selection_entry *e;
    int i;
    *norm2 = NULL;
    *nkept = 0;
    if (selection_cache == NULL) {
        selection_cache = calloc((size_t)nsrc_glob, sizeof(*selection_cache));
        if (selection_cache == NULL) err(" Exact visco PSV FWI: out of memory (data selection). ");
        selection_cache_nsrc = nsrc_glob;
    }
    if (ishot < 1 || ishot > selection_cache_nsrc)
        err(" Exact visco PSV FWI: shot outside the data-selection cache. ");
    e = &selection_cache[ishot - 1];
    *fill = (e->ntr_glob == 0);
    if (!*fill && e->ntr_glob != ntr_glob)
        err(" Exact visco PSV FWI: receiver count of a shot changed within a stage. ");

    if (*fill) {
        int *kill = NULL;
        e->ntr_glob = ntr_glob;
        e->kept = ivector(1, ntr_glob);
        e->picks = dvector(1, ntr_glob);
        e->trace_weight = dvector(1, ntr_glob);
        *norm2 = dvector(1, ntr_glob);
        if (TRKILL) {
            kill = ivector(1, ntr_glob);
            read_kill_row(ishot, nsrc_glob, ntr_glob, kill);
        }
        if (TIMEWIN == 1) visco_psv_exact_read_picks(ishot, ntr_glob, e->picks);
        else for (i = 1; i <= ntr_glob; i++) e->picks[i] = 0.0;
        for (i = 1; i <= ntr_glob; i++) {
            float offset = trace_offset(recpos, i, srcpos, ishot);
            e->kept[i] = !(OFFSET_MUTE && offset_muted(offset)) && !(TRKILL && kill[i] == 1);
            *nkept += e->kept[i];
            (*norm2)[i] = 0.0;
            e->trace_weight[i] = 0.0;
            if (e->kept[i] && DATA_WEIGHT == 2) {
                double x = fmax((double)offset, (double)DATA_WEIGHT_REF);
                e->trace_weight[i] = pow(x / (double)DATA_WEIGHT_REF, (double)DATA_WEIGHT_POWER);
            } else if (e->kept[i]) e->trace_weight[i] = 1.0;
        }
        if (kill) free_ivector(kill, 1, ntr_glob);
    }
    /* A shot without kept traces contributes nothing (the stage check
     * rejects a stage without any kept trace). */
    return e;
}

/* G1 trace weights from the accumulated norms; frees norm2. */
static void finish_trace_weights(struct selection_entry *e, int fill,
                                 double *norm2, int nkept) {
    int i;
    double nmax = 0.0;
    if (fill && DATA_WEIGHT == 1 && nkept > 0) {
        for (i = 1; i <= e->ntr_glob; i++)
            if (e->kept[i]) nmax = fmax(nmax, sqrt(norm2[i]));
        if (!(nmax > 0.0))
            err(" Exact visco PSV FWI: DATA_WEIGHT=1 finds no selected observed energy in a shot. ");
        for (i = 1; i <= e->ntr_glob; i++)
            if (e->kept[i])
                e->trace_weight[i] = 1.0 / fmax(sqrt(norm2[i]), (double)DATA_WEIGHT_EPS * nmax);
    }
    if (norm2) free_dvector(norm2, 1, e->ntr_glob);
}

void visco_psv_exact_selected_residual(struct seisPSV *seis,
        struct seisPSVfwi *fwi, int **recpos, int **recpos_loc, int ntr_glob,
        int ntr, int nsrc_glob, float **srcpos, int ishot, int ns, int iter,
        int swstestshot) {
    struct selection_entry *e;
    double *norm2 = NULL;
    int nkept = 0, fill;

    e = shot_entry(recpos, ntr_glob, nsrc_glob, srcpos, ishot, &fill, &norm2, &nkept);

    read_component(fwi, ishot, ntr_glob, ns, 1, iter);
    absorb_component(fwi, fwi->sectionvxdata, ntr, ntr_glob, ns, recpos_loc,
                     e->kept, e->picks, fill ? norm2 : NULL);
    read_component(fwi, ishot, ntr_glob, ns, 2, iter);
    absorb_component(fwi, fwi->sectionvydata, ntr, ntr_glob, ns, recpos_loc,
                     e->kept, e->picks, fill ? norm2 : NULL);

    finish_trace_weights(e, fill, norm2, nkept);

    /* The legacy calc_energy is not called: the PSV path never reads
     * seisPSVfwi.energy, and with TRKILL calc_energy leaks memory. */
    zero(&fwi->sectionvxdiff[1][1], ntr * ns);
    zero(&fwi->sectionvydiff[1][1], ntr * ns);
    fwi->L2 = weighted_residual(fwi->sectionvxdata, seis->sectionvx, fwi->sectionvxdiff,
                                ntr, ns, recpos_loc, e->trace_weight, e->picks,
                                swstestshot, fwi->L2);
    fwi->L2 = weighted_residual(fwi->sectionvydata, seis->sectionvy, fwi->sectionvydiff,
                                ntr, ns, recpos_loc, e->trace_weight, e->picks,
                                swstestshot, fwi->L2);
}

/* PSV-P-3c: data operator of one shot for the source estimation, on the
 * calling rank only.  bd receives B d of all global traces, vx block first
 * (trace i, sample k at [(c*ntr_glob + i-1)*ns + k-1], c = 0 vx, 1 vy), w the
 * weight W(trace, k) of the objective at the same position (identical for
 * both components).  The cache entry is filled as by the residual, from the
 * same observed data, so the weights are the weights of Phi. */
void visco_psv_exact_selection_operator(struct seisPSVfwi *fwi, int **recpos,
        int ntr_glob, int nsrc_glob, float **srcpos, int ishot, int ns,
        int iter, float *bd, double *w) {
    struct selection_entry *e;
    double *norm2 = NULL;
    int nkept = 0, fill, c, i, k;

    e = shot_entry(recpos, ntr_glob, nsrc_glob, srcpos, ishot, &fill, &norm2, &nkept);
    for (c = 0; c < 2; c++) {
        read_component(fwi, ishot, ntr_glob, ns, c + 1, iter);
        accumulate_norm2(fwi->sectionread, ntr_glob, ns, e->kept, e->picks,
                         fill ? norm2 : NULL);
        for (i = 1; i <= ntr_glob; i++)
            for (k = 1; k <= ns; k++)
                bd[((size_t)c * ntr_glob + (i - 1)) * ns + (k - 1)] = fwi->sectionread[i][k];
    }
    finish_trace_weights(e, fill, norm2, nkept);
    for (i = 1; i <= ntr_glob; i++)
        for (k = 1; k <= ns; k++) {
            double x = e->trace_weight[i] * visco_psv_exact_sample_weight(k, ns, e->picks[i]);
            w[(size_t)(i - 1) * ns + (k - 1)] = x;
            w[((size_t)ntr_glob + (i - 1)) * ns + (k - 1)] = x;
        }
}

/* Stage start: discards the weights of the previous stage, counts the kept
 * traces of all shots from geometry and the TRKILL file, rejects a stage
 * without any, and prints one stdout line on MYID 0 with the effective
 * settings.  With READREC = 2 the receivers are known only per shot: trace
 * masks (OFFSET_MUTE, TRKILL) are rejected there, so no trace is removed and
 * the count is reported as unavailable. */
void visco_psv_exact_data_selection_stage(int stage, int **recpos, int ntr_glob,
                                          float **srcpos, int nsrc_glob, int readrec) {
    long total = -1;
    selection_cache_clear();
    if (!visco_psv_exact_data_selection_active()) return;
    visco_psv_exact_data_selection_check();
    if (readrec == 2 && (OFFSET_MUTE != 0 || TRKILL != 0))
        err(" Exact visco PSV FWI: OFFSET_MUTE and TRKILL are not qualified with READREC=2 (per-shot receivers). ");
    if (TIMEWIN == 1 && readrec != 2) {
        double *picks = dvector(1, ntr_glob);
        int ishot;
        for (ishot = 1; ishot <= nsrc_glob; ishot++) visco_psv_exact_read_picks(ishot, ntr_glob, picks);
        free_dvector(picks, 1, ntr_glob);
    }
    if (readrec != 2) {
        int *kill = TRKILL ? ivector(1, ntr_glob) : NULL;
        int ishot, i;
        total = 0;
        for (ishot = 1; ishot <= nsrc_glob; ishot++) {
            if (TRKILL) read_kill_row(ishot, nsrc_glob, ntr_glob, kill);
            for (i = 1; i <= ntr_glob; i++) {
                float offset = trace_offset(recpos, i, srcpos, ishot);
                total += !(OFFSET_MUTE && offset_muted(offset)) && !(TRKILL && kill[i] == 1);
            }
        }
        if (kill) free_ivector(kill, 1, ntr_glob);
        if (total == 0)
            err(" Exact visco PSV FWI: the data selection removes every trace of the stage. ");
    }
    if (MYID != 0) return;
    printf(" Exact PSV data selection: stage %d TIME_FILT %d TIMEWIN %d GAMMA %g TWIN- %g TWIN+ %g"
           " OFFSET_MUTE %d OFFSETC %g TRKILL %d DATA_WEIGHT %d EPS %g POWER %g REF %g kept traces %ld\n",
           stage, TIME_FILT, TIMEWIN, GAMMA, TWLENGTH_MINUS, TWLENGTH_PLUS,
           OFFSET_MUTE, OFFSETC, TRKILL, DATA_WEIGHT, DATA_WEIGHT_EPS,
           DATA_WEIGHT_POWER, DATA_WEIGHT_REF, total);
}
