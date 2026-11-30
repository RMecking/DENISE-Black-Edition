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

#endif
