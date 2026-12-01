#ifndef DENISE_ELASTIC_PSV_IMAGE_CONDITIONING_H
#define DENISE_ELASTIC_PSV_IMAGE_CONDITIONING_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * A-1 image conditioning for the elastic P/SV M9 migration (docs/abb_a1_rtm.md).
 *
 * Pure FP64 post-processing of row-major [ny][nx] arrays. Nothing here calls
 * or changes the Born operator; the illumination accumulator consumes the
 * four retained background operands handed out by the read-only background
 * visitor of the operator.
 *
 *   W(x)    = sum_s sum_t (VXX^2 + VYX^2 + VXY^2 + VYY^2)      (Q1a)
 *   eps     = kappa * median(W)                               (all cells)
 *   I_illum = I_raw / (W + eps)
 *   g_Ip    = 2 Vp g_lambda,  g_Is = 2 Vs (g_mu - 2 g_lambda)  (I1, fixed rho)
 *   L[a]    = -(5-point Laplacian of a) / DH^2, zero on the outer frame (I2)
 */

/* The accumulator for W lives in src/PSV/elastic_psv_illumination_accumulate.h. */

/* eps = kappa * median(W) over all cells (even count: mean of the two central values). */
int denise_elastic_psv_illumination_epsilon(
    const double *w, size_t cells, double kappa, double *epsilon);

int denise_elastic_psv_image_compensate(
    const double *raw, const double *w, double epsilon, size_t cells,
    double *compensated);

int denise_elastic_psv_image_impedance(
    const double *g_lambda, const double *g_mu,
    const float *lambda, const float *mu, const float *rho, size_t cells,
    double *g_ip, double *g_is);

int denise_elastic_psv_image_laplacian(
    const double *image, int nx, int ny, double dh, double *filtered);

const char *denise_elastic_psv_image_conditioning_last_error(void);

#ifdef __cplusplus
}
#endif

#endif
