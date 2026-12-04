#ifndef DENISE_ELASTIC_PSV_ILLUMINATION_ACCUMULATE_H
#define DENISE_ELASTIC_PSV_ILLUMINATION_ACCUMULATE_H
/* A-1 source-side illumination accumulator (Q1a, docs/abb_a1_rtm.md).
 * Header-only so that every translation unit that includes the migration
 * drivers (tests, CUDA host bridge) needs no extra object. The CUDA kernel in
 * src/CUDA/m9_elastic_illumination.cuh evaluates the identical expression
 * order with explicitly rounded FP64 operations. */
#include <stddef.h>

struct denise_elastic_psv_illumination_visit {
    double *w;
    size_t cells;
};

/* w[p] += ((VXX^2 + VYX^2) + VXY^2) + VYY^2, operands widened to double. */
static inline void denise_elastic_psv_illumination_accumulate(
        double *w, const float *q, size_t cells) {
    size_t p;
    for (p = 0; p < cells; ++p) {
        double vxx = (double)q[p], vyx = (double)q[cells + p];
        double vxy = (double)q[2 * cells + p], vyy = (double)q[3 * cells + p];
        double sum = vxx * vxx;
        sum = sum + vyx * vyx;
        sum = sum + vxy * vxy;
        sum = sum + vyy * vyy;
        w[p] = w[p] + sum;
    }
}

static inline int denise_elastic_psv_illumination_visitor(
        void *user, int timestep, const float *four_strains) {
    struct denise_elastic_psv_illumination_visit *visit =
        (struct denise_elastic_psv_illumination_visit *)user;
    (void)timestep;
    if (!visit || !visit->w || !four_strains) return -1;
    denise_elastic_psv_illumination_accumulate(visit->w, four_strains, visit->cells);
    return 0;
}

/* A-2 separate class maps (Q1b, docs/abb_a2_lsrtm.md): squared stress
 * derivatives with respect to lambda and mu, cell-centred shear term.
 *   W_lambda += 2 * (VXX + VYY)^2
 *   W_mu     += ((4 VXX^2 + 4 VYY^2) + (VXY + VYX)^2)            */
static inline void denise_elastic_psv_illumination_accumulate_classes(
        double *wl, double *wm, const float *q, size_t cells) {
    size_t p;
    for (p = 0; p < cells; ++p) {
        double vxx = (double)q[p], vyx = (double)q[cells + p];
        double vxy = (double)q[2 * cells + p], vyy = (double)q[3 * cells + p];
        double t = vxx + vyy, u = vxy + vyx, s;
        wl[p] = wl[p] + 2.0 * (t * t);
        s = 4.0 * (vxx * vxx);
        s = s + 4.0 * (vyy * vyy);
        s = s + u * u;
        wm[p] = wm[p] + s;
    }
}

/* Visitor for any combination of maps; NULL maps are skipped. */
struct denise_elastic_psv_illumination_maps {
    double *w, *wl, *wm;
    size_t cells;
};

static inline int denise_elastic_psv_illumination_maps_visitor(
        void *user, int timestep, const float *four_strains) {
    struct denise_elastic_psv_illumination_maps *maps =
        (struct denise_elastic_psv_illumination_maps *)user;
    (void)timestep;
    if (!maps || !four_strains || (!maps->w && !(maps->wl && maps->wm))) return -1;
    if (maps->w) denise_elastic_psv_illumination_accumulate(maps->w, four_strains, maps->cells);
    if (maps->wl && maps->wm)
        denise_elastic_psv_illumination_accumulate_classes(maps->wl, maps->wm, four_strains, maps->cells);
    return 0;
}

#endif
