/* A-1 image conditioning: pure FP64 post-processing of M9 migration images.
 * See docs/abb_a1_rtm.md. No operator state is read or written here. */
#include "denise_elastic_psv_image_conditioning.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char conditioning_error[256];

static int conditioning_fail(const char *format, ...) {
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(conditioning_error, sizeof(conditioning_error), format, arguments);
    va_end(arguments);
    return -1;
}

const char *denise_elastic_psv_image_conditioning_last_error(void) {
    return conditioning_error[0] ? conditioning_error : "no A-1 image conditioning error";
}

static int compare_double(const void *left, const void *right) {
    double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

/* Owner decision 30.11.2026 (after R-1): eps = kappa * median(W) over all
 * cells; for an even count the mean of the two central values. */
int denise_elastic_psv_illumination_epsilon(
        const double *w, size_t cells, double kappa, double *epsilon) {
    double *sorted, median;
    size_t p;
    int any = 0;
    conditioning_error[0] = '\0';
    if (!w || !epsilon || !cells)
        return conditioning_fail("A-1 illumination epsilon requires a nonempty map");
    *epsilon = 0.0;
    if (!isfinite(kappa) || !(kappa > 0.0))
        return conditioning_fail("A-1 RTM_ILLUM_EPS must be finite and positive");
    for (p = 0; p < cells; ++p) {
        if (!isfinite(w[p]) || w[p] < 0.0)
            return conditioning_fail("A-1 illumination map is negative or nonfinite");
        if (w[p] > 0.0) any = 1;
    }
    if (!any)
        return conditioning_fail("A-1 illumination map is identically zero");
    sorted = (double *)malloc(cells * sizeof(double));
    if (!sorted) return conditioning_fail("A-1 cannot allocate the illumination median buffer");
    memcpy(sorted, w, cells * sizeof(double));
    qsort(sorted, cells, sizeof(double), compare_double);
    median = cells % 2 ? sorted[cells / 2]
                       : (sorted[cells / 2 - 1] + sorted[cells / 2]) / 2.0;
    free(sorted);
    *epsilon = kappa * median;
    if (!isfinite(*epsilon) || !(*epsilon > 0.0))
        return conditioning_fail("A-1 illumination epsilon (kappa * median W) is not finite and positive; more than half of the cells are unilluminated");
    return 0;
}

int denise_elastic_psv_image_compensate(
        const double *raw, const double *w, double epsilon, size_t cells,
        double *out) {
    size_t p;
    conditioning_error[0] = '\0';
    if (!raw || !w || !out || !cells)
        return conditioning_fail("A-1 compensation received a null array");
    if (!isfinite(epsilon) || !(epsilon > 0.0))
        return conditioning_fail("A-1 compensation epsilon must be finite and positive");
    for (p = 0; p < cells; ++p) {
        out[p] = raw[p] / (w[p] + epsilon);
        if (!isfinite(out[p]))
            return conditioning_fail("A-1 compensated image is nonfinite at cell %lu",
                                     (unsigned long)p);
    }
    return 0;
}

int denise_elastic_psv_image_impedance(
        const double *gl, const double *gm,
        const float *lambda, const float *mu, const float *rho, size_t cells,
        double *gip, double *gis) {
    size_t p;
    conditioning_error[0] = '\0';
    if (!gl || !gm || !lambda || !mu || !rho || !gip || !gis || !cells)
        return conditioning_fail("A-1 impedance transform received a null array");
    for (p = 0; p < cells; ++p) {
        double l = (double)lambda[p], m = (double)mu[p], r = (double)rho[p];
        double vp, vs;
        if (!(r > 0.0) || m < 0.0 || !(l + 2.0 * m > 0.0))
            return conditioning_fail("A-1 impedance transform requires rho>0, mu>=0, lambda+2mu>0");
        vp = sqrt((l + 2.0 * m) / r);
        vs = sqrt(m / r);
        gip[p] = 2.0 * vp * gl[p];
        gis[p] = 2.0 * vs * (gm[p] - 2.0 * gl[p]);
        if (!isfinite(gip[p]) || !isfinite(gis[p]))
            return conditioning_fail("A-1 impedance image is nonfinite at cell %lu",
                                     (unsigned long)p);
    }
    return 0;
}

int denise_elastic_psv_image_laplacian(
        const double *a, int nx, int ny, double dh, double *out) {
    int i, j;
    double h2;
    conditioning_error[0] = '\0';
    if (!a || !out || nx < 3 || ny < 3)
        return conditioning_fail("A-1 Laplacian requires at least 3x3 cells");
    if (!isfinite(dh) || !(dh > 0.0))
        return conditioning_fail("A-1 Laplacian requires positive DH");
    h2 = dh * dh;
    for (j = 0; j < ny; ++j)
        for (i = 0; i < nx; ++i) {
            size_t p = (size_t)j * (size_t)nx + (size_t)i;
            double c, sum;
            if (i == 0 || j == 0 || i == nx - 1 || j == ny - 1) {
                out[p] = 0.0;
                continue;
            }
            c = a[p];
            sum = (a[p + 1] - c) + (a[p - 1] - c);
            sum = sum + (a[p + (size_t)nx] - c);
            sum = sum + (a[p - (size_t)nx] - c);
            out[p] = -sum / h2;
            if (!isfinite(out[p]))
                return conditioning_fail("A-1 Laplacian image is nonfinite");
        }
    return 0;
}
