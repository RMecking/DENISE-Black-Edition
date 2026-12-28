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
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

static inline int exact_sh_agc(int norm) {
    return norm == 8 || norm == 16;
}

static inline int exact_sh_agc_valid(int half, double floor_rel, int nt) {
    return half >= 1 && half < nt && isfinite(floor_rel) && floor_rel > 0.0;
}

/* SH-S4b. W is trace-major, bar time-major. The active set and the
 * diagonal depend only on observed data. Include zero samples on live
 * traces in the RMS count. Every rank participates, even without traces.
 *
 * Part 1, collective: the fixed diagonal g2[i*nt + n] = mean of (W b)^2 over
 * the window + eps^2 for live traces i and samples n with W > 0; live[i] = 0
 * for traces left out; *empty = 1 if the shot has no energy (then objective
 * and cotangent are zero). */
static inline int exact_sh_agc_diagonal(MPI_Comm comm, int half, double floor_rel,
        int nr, int nt, float **obs, const double *w, double *g2, char *live,
        int *empty) {
    double local[2] = {0.0, 0.0}, shot[2], eps2;
    int i, n, k;
    *empty = 0;
    for (i = 0; i < nr; ++i) {
        double energy = 0.0;
        int count = 0;
        live[i] = 0;
        for (n = 1; n < nt; ++n) {
            double weight = w ? w[(size_t)i * nt + n] : 1.0;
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
    if (shot[1] == 0.0) {
        *empty = 1;
        return 0;
    }
    eps2 = floor_rel * floor_rel * (shot[0] / shot[1]);
    if (!(eps2 > 0.0) || !isfinite(eps2)) return -1;
    for (i = 0; i < nr; ++i) {
        const double *wi = w ? w + (size_t)i * nt : NULL;
        for (n = 1; n < nt; ++n)
            if ((!wi || wi[n] > 0.0) && obs[i+1][n+1] != 0.0f) break;
        if (n == nt) continue;
        live[i] = 1;
        for (n = 1; n < nt; ++n) {
            double weight = wi ? wi[n] : 1.0;
            double sum = 0.0;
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
            g2[(size_t)i * nt + n] = sum / count + eps2;
        }
    }
    return 0;
}

/* Part 2, local: J = 1/2 sum (W(s-d))^2 / g^p and the cotangent W(W(s-d))/g^p
 * for a fixed diagonal, p = 1 for LNORM 8 and 2 for LNORM 16. */
static inline void exact_sh_agc_residual(int norm, int nr, int nt, float **syn,
        float **obs, const double *w, const double *g2, const char *live,
        int empty, double *bar, double *objective) {
    int i, n;
    *objective = 0.0;
    if (bar)
        for (i = 0; i < nr; ++i)
            for (n = 0; n < nt; ++n) bar[(size_t)n * nr + i] = 0.0;
    if (empty) return;
    for (i = 0; i < nr; ++i) {
        const double *wi = w ? w + (size_t)i * nt : NULL;
        if (!live[i]) continue;
        for (n = 1; n < nt; ++n) {
            double weight = wi ? wi[n] : 1.0;
            double g = g2[(size_t)i * nt + n], residual, dual;
            if (weight <= 0.0) continue;
            residual = weight * ((double)syn[i+1][n+1] - obs[i+1][n+1]);
            dual = residual / (norm == 8 ? sqrt(g) : g);
            *objective += 0.5 * residual * dual;
            if (bar) bar[(size_t)n * nr + i] = weight * dual;
        }
    }
}

/* Both parts in one call, without reuse (unit reference). */
static inline int exact_sh_agc_shot(MPI_Comm comm, int norm, int half,
        double floor_rel, int nr, int nt, float **syn, float **obs,
        const double *w, double *bar, double *objective) {
    size_t cells = (size_t)(nr > 0 ? nr : 1) * (size_t)nt;
    double *g2 = (double *)malloc(cells * sizeof(*g2));
    char *live = (char *)malloc((size_t)(nr > 0 ? nr : 1));
    int empty, status = (g2 && live) ? 0 : -1, ok;
    *objective = 0.0;
    /* Allocation is local; agree before the collective part. */
    ok = status == 0;
    if (MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm) != MPI_SUCCESS || !ok)
        status = -1;
    if (status == 0)
        status = exact_sh_agc_diagonal(comm, half, floor_rel, nr, nt, obs, w, g2, live, &empty);
    if (status == 0)
        exact_sh_agc_residual(norm, nr, nt, syn, obs, w, g2, live, empty, bar, objective);
    free(g2);
    free(live);
    return status;
}

/* Exact 64-bit fingerprint input of the diagonal: sizes, window, floor and
 * the bits of the observed samples and weights it reads. */
static inline unsigned long long exact_sh_agc_fingerprint(int half, double floor_rel,
        int nr, int nt, float **obs, const double *w) {
    unsigned long long h = 0x6a09e667f3bcc908ULL, x;
    int i, n;
#define EXACT_SH_AGC_MIX(v) (x = (v), h = (h ^ x) * 0x9e3779b97f4a7c15ULL, h ^= h >> 29)
    EXACT_SH_AGC_MIX((unsigned long long)(unsigned)half);
    EXACT_SH_AGC_MIX((unsigned long long)(unsigned)nr);
    EXACT_SH_AGC_MIX((unsigned long long)(unsigned)nt);
    memcpy(&x, &floor_rel, sizeof(x));
    EXACT_SH_AGC_MIX(x);
    for (i = 0; i < nr; ++i)
        for (n = 1; n < nt; ++n) {
            unsigned int b;
            memcpy(&b, &obs[i+1][n+1], sizeof(b));
            EXACT_SH_AGC_MIX((unsigned long long)b);
            if (w) {
                memcpy(&x, &w[(size_t)i * nt + n], sizeof(x));
                EXACT_SH_AGC_MIX(x);
            }
        }
#undef EXACT_SH_AGC_MIX
    return h;
}

/* Production path: the diagonal depends only on observed data, window and
 * floor, so it is computed once per shot slot and stage and reused by the
 * gradient, every line-search trial and ITERMAX 0.  Reuse needs equal sizes,
 * window, floor and fingerprint on every rank of the group (agreed
 * collectively); anything else recomputes.  Results are bitwise those of
 * exact_sh_agc_shot.  DENISE_SH_AGC_CACHE=0 disables reuse (check). */
struct exact_sh_agc_cache_entry {
    int slot, nr, nt, half, empty, valid;
    double floor_rel;
    unsigned long long fingerprint;
    size_t cells;
    double *g2;
    char *live;
};

static inline int exact_sh_agc_shot_cached(MPI_Comm comm, int slot, int norm, int half,
        double floor_rel, int nr, int nt, float **syn, float **obs,
        const double *w, double *bar, double *objective) {
    static struct exact_sh_agc_cache_entry *cache = NULL;
    static int ncache = 0;
    struct exact_sh_agc_cache_entry *e = NULL;
    const char *env = getenv("DENISE_SH_AGC_CACHE");
    unsigned long long fp;
    size_t cells = (size_t)(nr > 0 ? nr : 1) * (size_t)nt;
    int k, hit = 0, ok, status = 0;
    *objective = 0.0;
    if (env && env[0] == '0' && env[1] == '\0')
        return exact_sh_agc_shot(comm, norm, half, floor_rel, nr, nt, syn, obs, w, bar, objective);
    fp = exact_sh_agc_fingerprint(half, floor_rel, nr, nt, obs, w);
    for (k = 0; k < ncache; ++k)
        if (cache[k].slot == slot) e = &cache[k];
    hit = e && e->valid && e->nr == nr && e->nt == nt && e->half == half &&
          e->floor_rel == floor_rel && e->fingerprint == fp;
    if (MPI_Allreduce(MPI_IN_PLACE, &hit, 1, MPI_INT, MPI_MIN, comm) != MPI_SUCCESS)
        return -1;
    if (!hit) {
        if (!e) {
            struct exact_sh_agc_cache_entry *grown = (struct exact_sh_agc_cache_entry *)
                    realloc(cache, (size_t)(ncache + 1) * sizeof(*cache));
            if (grown) {
                cache = grown;
                e = &cache[ncache++];
                memset(e, 0, sizeof(*e));
                e->slot = slot;
            }
        }
        if (e) {
            e->valid = 0;
            if (e->cells < cells) {
                double *g2 = (double *)realloc(e->g2, cells * sizeof(*g2));
                char *live = g2 ? (char *)realloc(e->live, (size_t)(nr > 0 ? nr : 1)) : NULL;
                if (g2) e->g2 = g2;
                if (live) e->live = live;
                if (g2 && live) e->cells = cells;
            }
        }
        ok = e && e->cells >= cells;
        if (MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm) != MPI_SUCCESS || !ok)
            return -1;
        status = exact_sh_agc_diagonal(comm, half, floor_rel, nr, nt, obs, w, e->g2,
                                       e->live, &e->empty);
        if (status != 0) return status;
        e->nr = nr;
        e->nt = nt;
        e->half = half;
        e->floor_rel = floor_rel;
        e->fingerprint = fp;
        e->valid = 1;
    }
    exact_sh_agc_residual(norm, nr, nt, syn, obs, w, e->g2, e->live, e->empty, bar, objective);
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

/* SH-FENSTER-01 (docs/sh_fenster_01_contract.md): several windows per trace. */
#define EXACT_SH_WINDOWS_MAX 6

/* Condition of the shot evaluators on the windows of a stage (local). */
static inline int exact_sh_windows_valid(int count, const double *factor,
        const double *trace, const double *weights, int norm, int scope) {
    int w, positive = 0;
    if ((count < 1) || (count > EXACT_SH_WINDOWS_MAX) || (factor == NULL) ||
            (trace == NULL) || (weights == NULL) || (norm != 5) || (scope != 0))
        return 0;
    for (w = 0; w < count; ++w) {
        if (!isfinite(factor[w]) || (factor[w] < 0.0)) return 0;
        if (factor[w] > 0.0) positive = 1;
    }
    return positive;
}

/* Adds factor * W (c2 a - c1 b) of trace i to bar[n*nrec+i].  A zero entry
 * is replaced, not added to: one window with factor 1 then gives the entries
 * of exact_sh_ncc_trace_adjoint in every bit, including the sign of zero. */
static inline void exact_sh_ncc_trace_adjoint_add(int i, int nrec, int nt,
        float **syn, float **obs, const double *w, double factor, double c1,
        double c2, double *bar) {
    int n;
    for (n = 1; n < nt; ++n) {
        double wn = w[(size_t)i * nt + n];
        double a = wn * (double)syn[i + 1][n + 1];
        double b = wn * (double)obs[i + 1][n + 1];
        double part = factor * (wn * (c2 * a - c1 * b));
        double *entry = &bar[(size_t)n * nrec + i];
        *entry = (*entry == 0.0) ? part : *entry + part;
    }
}

/* Shot misfit and adjoint source of LNORM 5, NKK_SCOPE 0, over count windows:
 *     J = sum_w factor[w] sum_i (1 - c_wi),
 * every window with its own eps_w = floor_rel * mean |b_wi| of this shot.
 * weights: window w, trace i, sample n+1 at (w*nrec + i)*nt + n.  bar: NULL
 * or zeroed [nt*nrec].  trace[(w*nrec + i)*3]: 1 if the trace has observed
 * energy in the window (0 otherwise), c_wi, |b_wi|^2.  A window with factor 0
 * fills trace only.  Collective on comm.  Returns 0, or -2 if an MPI call
 * failed. */
static inline int exact_sh_ncc_windows_shot(MPI_Comm comm, double floor_rel,
        int count, const double *factor, int nrec, int nt, float **syn,
        float **obs, const double *weights, double *bar, double *trace,
        double *local_objective) {
    double local[2 * EXACT_SH_WINDOWS_MAX], global[2 * EXACT_SH_WINDOWS_MAX];
    double total = 0.0, ab, aa, bb;
    int i, v;

    *local_objective = 0.0;
    for (v = 0; v < 2 * EXACT_SH_WINDOWS_MAX; ++v) { local[v] = 0.0; global[v] = 0.0; }
    for (v = 0; v < count; ++v)
        for (i = 0; i < nrec; ++i) {
            exact_sh_ncc_trace_sums(i, nt, syn, obs,
                    weights + (size_t)v * nrec * nt, &ab, &aa, &bb);
            if (bb > 0.0) { local[2 * v] += sqrt(bb); local[2 * v + 1] += 1.0; }
        }
    /* always the full length: the order of the sums must not depend on count */
    if (MPI_Allreduce(local, global, 2 * EXACT_SH_WINDOWS_MAX, MPI_DOUBLE, MPI_SUM,
                      comm) != MPI_SUCCESS)
        return -2;

    for (v = 0; v < count; ++v) {
        const double *w = weights + (size_t)v * nrec * nt;
        double eps, objective = 0.0;
        for (i = 0; i < nrec; ++i) {
            double *out = trace + ((size_t)v * nrec + i) * 3;
            out[0] = 0.0; out[1] = 0.0; out[2] = 0.0;
        }
        if (!(global[2 * v + 1] > 0.0)) continue;   /* no observed energy */
        eps = floor_rel * (global[2 * v] / global[2 * v + 1]);
        for (i = 0; i < nrec; ++i) {
            double *out = trace + ((size_t)v * nrec + i) * 3;
            double na, nb;
            exact_sh_ncc_trace_sums(i, nt, syn, obs, w, &ab, &aa, &bb);
            if (!(bb > 0.0)) continue;
            nb = sqrt(bb);
            na = sqrt(aa + eps * eps);
            out[0] = 1.0; out[1] = ab / (na * nb); out[2] = bb;
            if (!(factor[v] > 0.0)) continue;       /* observation window */
            objective += 1.0 - ab / (na * nb);
            if (bar != NULL)
                exact_sh_ncc_trace_adjoint_add(i, nrec, nt, syn, obs, w, factor[v],
                        1.0 / (na * nb), ab / (na * na * na * nb), bar);
        }
        if (factor[v] > 0.0) total += factor[v] * objective;
    }
    *local_objective = total;
    return 0;
}

#endif
