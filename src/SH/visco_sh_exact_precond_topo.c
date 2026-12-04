/*
 * SH-PRECOND-TOPO-01: receiver-sum term of the illumination preconditioner
 * (A), receiver taper (B) and topography depth taper (C) at the exact
 * viscoelastic SH optimizer boundary.
 * Contract: docs/sh_precond_topo_01_contract.md.
 *
 * A replaces the receiver-line term R of SH-PRECOND-01 mode 2; B and C are
 * further factors of the search-direction metric, combined with the source
 * taper of SH-MASK-01 as a minimum.  The raw gradient, the objective and the
 * line search are not changed.  B and C have a floor f > 0 and fix no cell.
 * The optional depth gain G of C multiplies the combined taper.
 *
 * The unit uses no parameter globals and does not call err(); only
 * visco_sh_exact_build_topo_taper is collective on the shot-group communicator.
 */

#include <limits.h>
#include "fd.h"

static int topo_rows_valid(float **field, int ny) {
    int j;
    if (field == NULL) return 0;
    for (j = 1; j <= ny; ++j)
        if (field[j] == NULL) return 0;
    return 1;
}

static int topo_receivers_valid(int **recpos, int ntr) {
    return (ntr >= 1) && (recpos != NULL) && (recpos[1] != NULL) &&
           (recpos[2] != NULL);
}

/* A: R(I,J) = sum_k 1 / sqrt((I-I_k)^2 + (J-J_k)^2 + 1), global grid cells,
 * receivers in file order, summed in double, stored as float (the receiver
 * term of the exact visco-PSV path).  Local, not collective. */
int visco_sh_exact_build_receiver_sum_term(float **term, int nx, int ny,
        int pos_x, int pos_y, int **recpos, int ntr) {
    int i, j, k;
    double di, dj, sum;

    if ((nx < 1) || (ny < 1) || (pos_x < 0) || (pos_y < 0) ||
            !topo_rows_valid(term, ny) || !topo_receivers_valid(recpos, ntr))
        return -1;
    for (j = 1; j <= ny; ++j) {
        for (i = 1; i <= nx; ++i) {
            sum = 0.0;
            for (k = 1; k <= ntr; ++k) {
                di = (double)(pos_x * nx + i - recpos[1][k]);
                dj = (double)(pos_y * ny + j - recpos[2][k]);
                sum += 1.0 / sqrt(di * di + dj * dj + 1.0);
            }
            term[j][i] = (float)sum;
        }
    }
    return 0;
}

static int topo_floor_valid(float floor_value) {
    return isfinite(floor_value) && (floor_value > 0.0f) && (floor_value < 1.0f);
}

/* f + (1 - f) sin^2(pi d / (2 L)) for 0 <= d < L, 1 for d >= L (double). */
static double topo_ramp(double d, double length, double floor_value) {
    const double pi = 3.14159265358979323846;
    double s;

    if (d >= length) return 1.0;
    s = sin(pi * d / (2.0 * length));
    return floor_value + (1.0 - floor_value) * s * s;
}

/* B: T_rec = min over receivers of ramp(r), r = dh sqrt(dI^2 + dJ^2) to the
 * receiver cell (recpos), with radius R and floor f.  Local, not collective;
 * on invalid arguments nothing is written. */
int visco_sh_exact_build_receiver_taper(float **taper, int nx, int ny,
        int pos_x, int pos_y, float dh, int **recpos, int ntr, float radius,
        float floor_value) {
    int i, j, k, ig, jg, di, dj;
    double t, ts, r, reach;

    if ((nx < 1) || (ny < 1) || (pos_x < 0) || (pos_y < 0) ||
            !topo_rows_valid(taper, ny) || !topo_receivers_valid(recpos, ntr) ||
            !isfinite(dh) || (dh <= 0.0f) || !isfinite(radius) ||
            (radius < dh) || !topo_floor_valid(floor_value)) return -1;
    reach = (double)radius / (double)dh;      /* in cells: beyond it ts = 1 */
    for (j = 1; j <= ny; ++j) {
        for (i = 1; i <= nx; ++i) {
            ig = pos_x * nx + i;
            jg = pos_y * ny + j;
            t = 1.0;
            for (k = 1; k <= ntr; ++k) {
                di = ig - recpos[1][k];
                dj = jg - recpos[2][k];
                if (((double)abs(di) >= reach + 1.0) ||
                        ((double)abs(dj) >= reach + 1.0)) continue;
                r = (double)dh * sqrt((double)di * (double)di +
                                      (double)dj * (double)dj);
                ts = topo_ramp(r, (double)radius, (double)floor_value);
                if (ts < t) t = ts;
            }
            taper[j][i] = (float)t;
        }
    }
    return 0;
}

/* Depth factor of C below the column top: taper (gain == 0) or gain. */
static double topo_depth_value(int gain, double z, double length,
        double floor_value, double exponent, double clip) {
    if (!gain) return topo_ramp(z, length, floor_value);
    if (z <= length) return 1.0;
    return pow(((z < clip) ? z : clip) / length, exponent);
}

/* Shared body of C (gain 0) and its depth gain (gain 1).  J_top(I) =
 * smallest global row J with mask 1 in column I (the mask after the CPML and
 * file masks); z = dh * max(0, J - J_top(I)); 1 in a column without a free
 * cell.  Collective (column tops over the shot group).  Returns 0, -1
 * (arguments, nothing written) or -2 (MPI or allocation, nothing written). */
static int topo_depth_field(int gain, float **field, float **mask, int nx,
        int ny, int pos_x, int pos_y, int nxg, float dh, float length,
        float floor_value, float exponent, float clip) {
    int i, j, ig, local_bad = 0, any_bad = 0, status = 0;
    int *top_local = NULL, *top = NULL;
    const int none = INT_MAX;

    if ((nx < 1) || (ny < 1) || (pos_x < 0) || (pos_y < 0) ||
            (nxg < (pos_x + 1) * nx) || !topo_rows_valid(field, ny) ||
            !topo_rows_valid(mask, ny) || !isfinite(dh) || (dh <= 0.0f) ||
            !isfinite(length) || (length < dh)) local_bad = 1;
    if (!gain && !topo_floor_valid(floor_value)) local_bad = 1;
    if (gain && (!isfinite(exponent) || !(exponent > 0.0f) || !isfinite(clip) ||
                 (clip < length))) local_bad = 1;
    if (!local_bad) {
        top_local = (int *)malloc((size_t)nxg * sizeof(int));
        top = (int *)malloc((size_t)nxg * sizeof(int));
        if ((top_local == NULL) || (top == NULL)) local_bad = 2;
    }
    if (MPI_Allreduce(&local_bad, &any_bad, 1, MPI_INT, MPI_MAX,
                      denise_sh_group_comm()) != MPI_SUCCESS) any_bad = 2;
    if (any_bad) {
        status = (any_bad == 1) ? -1 : -2;
        goto done;
    }

    for (ig = 0; ig < nxg; ++ig) top_local[ig] = none;
    for (i = 1; i <= nx; ++i) {
        for (j = 1; j <= ny; ++j) {
            if (mask[j][i] == 1.0f) {
                top_local[pos_x * nx + i - 1] = pos_y * ny + j;
                break;
            }
        }
    }
    if (MPI_Allreduce(top_local, top, nxg, MPI_INT, MPI_MIN,
                      denise_sh_group_comm()) != MPI_SUCCESS) {
        status = -2;
        goto done;
    }
    for (j = 1; j <= ny; ++j) {
        for (i = 1; i <= nx; ++i) {
            int jtop = top[pos_x * nx + i - 1], depth;
            if (jtop == none) {
                field[j][i] = 1.0f;
                continue;
            }
            depth = pos_y * ny + j - jtop;
            if (depth < 0) depth = 0;
            field[j][i] = (float)topo_depth_value(gain, (double)dh * (double)depth,
                    (double)length, (double)floor_value, (double)exponent,
                    (double)clip);
        }
    }
done:
    free(top_local);
    free(top);
    return status;
}

/* C: T_topo = ramp(z) with length L and floor f (contract section 5). */
int visco_sh_exact_build_topo_taper(float **taper, float **mask, int nx,
        int ny, int pos_x, int pos_y, int nxg, float dh, float length,
        float floor_value) {
    return topo_depth_field(0, taper, mask, nx, ny, pos_x, pos_y, nxg, dh,
                            length, floor_value, 0.0f, 0.0f);
}

/* C depth gain: G = 1 for z <= L, (min(z, z_clip) / L)^p below (contract
 * section 5a); p > 0, z_clip >= L. */
int visco_sh_exact_build_topo_gain(float **gain, float **mask, int nx,
        int ny, int pos_x, int pos_y, int nxg, float dh, float length,
        float exponent, float clip) {
    return topo_depth_field(1, gain, mask, nx, ny, pos_x, pos_y, nxg, dh,
                            length, 0.5f, exponent, clip);
}

/* taper <- (float)((double)taper * (double)gain) on all own cells. */
int visco_sh_exact_apply_topo_gain(float **taper, float **gain, int nx,
        int ny) {
    int i, j;

    if ((nx < 1) || (ny < 1) || !topo_rows_valid(taper, ny) ||
            !topo_rows_valid(gain, ny)) return -1;
    for (j = 1; j <= ny; ++j)
        for (i = 1; i <= nx; ++i)
            taper[j][i] = (float)((double)taper[j][i] * (double)gain[j][i]);
    return 0;
}

/* taper <- min(taper, other) on all own cells (exact float comparison). */
int visco_sh_exact_taper_minimum(float **taper, float **other, int nx,
        int ny) {
    int i, j;

    if ((nx < 1) || (ny < 1) || !topo_rows_valid(taper, ny) ||
            !topo_rows_valid(other, ny)) return -1;
    for (j = 1; j <= ny; ++j)
        for (i = 1; i <= nx; ++i)
            if (other[j][i] < taper[j][i]) taper[j][i] = other[j][i];
    return 0;
}
