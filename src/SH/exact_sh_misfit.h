#ifndef DENISE_EXACT_SH_MISFIT_H
#define DENISE_EXACT_SH_MISFIT_H

/* SH-S4: normalized cross-correlation (LNORM 5) of the exact viscoelastic SH
 * FWI, per trace (NKK_SCOPE 0) or per shot (NKK_SCOPE 1).
 * Contract: docs/sh_s4_robust_misfits.md.
 *
 * With the stage filter B already applied to source and observed data
 * (SH-S2) and the fixed SH-S2 weights W (window, offset mute, last sample),
 * a = W s and b = W d over the samples k = 2..NT (index n = 1..NT-1, sample
 * n+1, as the L2 objective).  For one normalization unit u (a trace, or the
 * whole shot section)
 *
 *     J_u = 1 - a.b / (n_a |b|),   n_a = sqrt(a.a + eps^2),
 *     dJ_u/ds = W [ -b / (n_a |b|) + (a.b) a / (n_a^3 |b|) ],
 *
 * with eps = floor * (mean of |b| over the units of the shot with |b| > 0).
 * eps depends on the observed data only, so the gradient stays exact.
 * Traces with |b| = 0 (fully muted or dead) are left out in both scopes:
 * they contribute neither objective, sums nor adjoint source. */

#include <math.h>
#include <stddef.h>
#include <mpi.h>

static inline int exact_sh_agc(int norm) {
    return norm == 8 || norm == 16;
}

static inline int exact_sh_agc_valid(int half, double floor_rel, int nt) {
    return half >= 1 && half < nt && isfinite(floor_rel) && floor_rel > 0.0;
}

/* SH-S4b. W is trace-major, bar time-major. The active set and the
 * diagonal depend only on observed data. Include zero samples on live
 * traces in the RMS count. Every rank participates, even without traces. */
static inline int exact_sh_agc_shot(MPI_Comm comm, int norm, int half,
        double floor_rel, int nr, int nt, float **syn, float **obs,
        const double *w, double *bar, double *objective) {
    double local[2] = {0.0, 0.0}, shot[2], eps2;
    int i, n, k;
    *objective = 0.0;
    for (i = 0; i < nr; ++i) {
        double energy = 0.0;
        int count = 0;
        if (bar) bar[i] = 0.0;
        for (n = 1; n < nt; ++n) {
            double weight = w ? w[(size_t)i * nt + n] : 1.0;
            if (bar) bar[(size_t)n * nr + i] = 0.0;
            if (weight > 0.0) {
                double b = weight * obs[i+1][n+1];
                energy += b*b;
                ++count;
            }
        }
        if (energy != 0.0) {
            local[0] += energy;
            local[1] += count;
        }
    }
    if (MPI_Allreduce(local, shot, 2, MPI_DOUBLE, MPI_SUM, comm) != MPI_SUCCESS ||
            !isfinite(shot[0])) return -1;
    if (shot[1] == 0.0) return 0;
    eps2 = floor_rel * floor_rel * (shot[0] / shot[1]);
    if (!(eps2 > 0.0) || !isfinite(eps2)) return -1;
    for (i = 0; i < nr; ++i) {
        const double *wi = w ? w + (size_t)i * nt : NULL;
        for (n = 1; n < nt; ++n)
            if ((!wi || wi[n] > 0.0) && obs[i+1][n+1] != 0.0f) break;
        if (n == nt) continue;
        for (n = 1; n < nt; ++n) {
            double weight = wi ? wi[n] : 1.0;
            double sum = 0.0, g2, residual, dual;
            int count = 0, last = half < nt-n ? n+half : nt-1;
            if (weight <= 0.0) continue;
            /* Sum locally to avoid subtracting two large prefix sums
             * in quiet windows following strong arrivals. */
            for (k = n > half ? n-half : 1; k <= last; ++k) {
                double wk = wi ? wi[k] : 1.0;
                if (wk > 0.0) {
                    double b = wk * obs[i+1][k+1];
                    sum += b*b;
                    ++count;
                }
            }
            g2 = sum / count + eps2;
            residual = weight * ((double)syn[i+1][n+1] - obs[i+1][n+1]);
            dual = residual / (norm == 8 ? sqrt(g2) : g2);
            *objective += 0.5 * residual * dual;
            if (bar) bar[(size_t)n * nr + i] = weight * dual;
        }
    }
    return 0;
}

#define EXACT_SH_NCC_DEFAULT_FLOOR 1.0e-3

/* Effective relative floor of records 176/177 (0 = built-in value). */
static inline double exact_sh_s4_floor(void) {
    extern float NKK_FLOOR;
    return (NKK_FLOOR == 0.0f) ? EXACT_SH_NCC_DEFAULT_FLOOR : (double)NKK_FLOOR;
}

/* Accepted SH-S4 controls of the current workflow stage (local; the caller
 * decides collectively).  Returns 1 if valid. */
static inline int exact_sh_s4_config_valid(void) {
    extern int LNORM, INV_STF, NORMALIZE, NKK_SCOPE;
    extern float NKK_FLOOR;
    if ((NKK_SCOPE != 0) && (NKK_SCOPE != 1)) return 0;
    if (!isfinite(NKK_FLOOR) || (NKK_FLOOR < 0.0f)) return 0;
    if (exact_sh_agc(LNORM))
        return (INV_STF == 0 || INV_STF == 3) && NORMALIZE == 0;
    if ((LNORM != 2) && (LNORM != 5)) return 0;
    if ((LNORM == 5) && ((INV_STF == 1) || (NORMALIZE != 0))) return 0;
    return 1;
}

/* Sums of one trace over the samples n = 1..nt-1 (sample n+1). */
static inline void exact_sh_ncc_trace_sums(int i, int nt, float **syn,
        float **obs, const double *w, double *ab, double *aa, double *bb) {
    int n;
    *ab = 0.0; *aa = 0.0; *bb = 0.0;
    for (n = 1; n < nt; ++n) {
        double wn = (w == NULL) ? 1.0 : w[(size_t)i * nt + n];
        double a = wn * (double)syn[i + 1][n + 1];
        double b = wn * (double)obs[i + 1][n + 1];
        *ab += a * b; *aa += a * a; *bb += b * b;
    }
}

/* Adjoint source W (c2 a - c1 b) of trace i into bar[n*nrec+i]. */
static inline void exact_sh_ncc_trace_adjoint(int i, int nrec, int nt,
        float **syn, float **obs, const double *w, double c1, double c2,
        double *bar) {
    int n;
    for (n = 1; n < nt; ++n) {
        double wn = (w == NULL) ? 1.0 : w[(size_t)i * nt + n];
        double a = wn * (double)syn[i + 1][n + 1];
        double b = wn * (double)obs[i + 1][n + 1];
        bar[(size_t)n * nrec + i] = wn * (c2 * a - c1 * b);
    }
}

/* Shot misfit and adjoint source of LNORM 5 on this rank's receivers.
 * syn, obs: [1..nrec][1..nt] (DENISE layout); w: SH-S2 weights
 * w[i*nt+n] of sample n+1 or NULL (all 1); bar: NULL or [nt*nrec], entry
 * n*nrec+i of sample n+1 (entries of n = 0 and of traces with |b| = 0 are
 * left untouched).  *local_objective receives this rank's part: the MPI_SUM
 * over comm is the shot objective.  Collective on comm.  Returns 0, or -2
 * if an MPI call failed. */
static inline int exact_sh_ncc_shot(MPI_Comm comm, int scope, double floor_rel,
        int nrec, int nt, float **syn, float **obs, const double *w,
        double *bar, double *local_objective) {
    double local[3] = {0.0, 0.0, 0.0}, global[3] = {0.0, 0.0, 0.0};
    double objective = 0.0, ab, aa, bb;
    int i, rank = 0;

    *local_objective = 0.0;
    /* scope 0: sum of |b_i| and number of traces with |b_i| > 0;
     * scope 1: a.b, a.a and b.b of the local traces with |b_i| > 0 (a
     * trace without observed energy is left out of both scopes) */
    for (i = 0; i < nrec; ++i) {
        exact_sh_ncc_trace_sums(i, nt, syn, obs, w, &ab, &aa, &bb);
        if (scope == 0) {
            if (bb > 0.0) { local[0] += sqrt(bb); local[1] += 1.0; }
        } else if (bb > 0.0) {
            local[0] += ab; local[1] += aa; local[2] += bb;
        }
    }
    if (MPI_Allreduce(local, global, 3, MPI_DOUBLE, MPI_SUM, comm) != MPI_SUCCESS)
        return -2;

    if (scope == 0) {
        double eps;
        if (!(global[1] > 0.0)) return 0;       /* no observed energy: J = 0 */
        eps = floor_rel * (global[0] / global[1]);
        for (i = 0; i < nrec; ++i) {
            double na, nb;
            exact_sh_ncc_trace_sums(i, nt, syn, obs, w, &ab, &aa, &bb);
            if (!(bb > 0.0)) continue;
            nb = sqrt(bb);
            na = sqrt(aa + eps * eps);
            objective += 1.0 - ab / (na * nb);
            if (bar != NULL)
                exact_sh_ncc_trace_adjoint(i, nrec, nt, syn, obs, w,
                        1.0 / (na * nb), ab / (na * na * na * nb), bar);
        }
    } else {
        double na, nb, eps;
        if (!(global[2] > 0.0)) return 0;
        nb = sqrt(global[2]);
        eps = floor_rel * nb;
        na = sqrt(global[1] + eps * eps);
        if (MPI_Comm_rank(comm, &rank) != MPI_SUCCESS) return -2;
        /* the shot value once, on rank 0 of comm (exact under MPI_SUM) */
        if (rank == 0) objective = 1.0 - global[0] / (na * nb);
        if (bar != NULL)
            for (i = 0; i < nrec; ++i) {
                exact_sh_ncc_trace_sums(i, nt, syn, obs, w, &ab, &aa, &bb);
                if (!(bb > 0.0)) continue;
                exact_sh_ncc_trace_adjoint(i, nrec, nt, syn, obs, w,
                        1.0 / (na * nb), global[0] / (na * na * na * nb), bar);
            }
    }
    *local_objective = objective;
    return 0;
}

#endif
