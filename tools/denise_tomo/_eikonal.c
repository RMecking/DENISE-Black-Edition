/* S6-STARTMODELL-01: factored eikonal solver by fast sweeping (contract section 4).
 *
 * Same discrete scheme and the same order as the NumPy kernel in eikonal.py: each
 * sweep visits anti-diagonals; the nodes of one anti-diagonal are updated from the
 * values at the start of that anti-diagonal (a buffer), as NumPy does.
 *
 * Arrays are [y][x] row-major (index j * nx + i); node (j, i) lies at
 * x = (i + 1) dh, y = (j + 1) dh.  Build: cc -O2 -ffp-contract=off -fPIC -shared.
 */
#include <math.h>
#include <stdlib.h>

#define R0_NODES 2.0

/* neighbour access: value or +inf outside the grid / in air */
static double tau_nb(const double *tau, const unsigned char *soil, int nx, int ny, int i, int j)
{
    if (i < 0 || i >= nx || j < 0 || j >= ny || !soil[j * nx + i]) return INFINITY;
    return tau[j * nx + i];
}

static double T_nb(const double *tau, const double *t0, const unsigned char *soil, int nx, int ny, int i, int j)
{
    if (i < 0 || i >= nx || j < 0 || j >= ny || !soil[j * nx + i]) return INFINITY;
    return tau[j * nx + i] * t0[j * nx + i];
}

/* upwind data along direction (di, dj): minus neighbour (i - di, j - dj), plus (i + di, j + dj) */
static void axis_data(const double *tau, const double *t0, const unsigned char *soil, int nx, int ny,
                      int i, int j, int di, int dj, int order, int *has, double *sig, double *c, double *tt)
{
    double tm = T_nb(tau, t0, soil, nx, ny, i - di, j - dj);
    double tp = T_nb(tau, t0, soil, nx, ny, i + di, j + dj);
    int use_m = (tm <= tp);
    double ta_T = use_m ? tm : tp;
    double ta = use_m ? tau_nb(tau, soil, nx, ny, i - di, j - dj) : tau_nb(tau, soil, nx, ny, i + di, j + dj);
    *has = isfinite(ta_T);
    *sig = use_m ? 1.0 : -1.0;
    *c = 1.0;
    *tt = ta;
    if (order == 2 && *has) {
        int i2 = use_m ? i - 2 * di : i + 2 * di, j2 = use_m ? j - 2 * dj : j + 2 * dj;
        double taa_T = T_nb(tau, t0, soil, nx, ny, i2, j2);
        if (isfinite(taa_T) && taa_T <= ta_T) {
            *c = 1.5;
            *tt = (4.0 * ta - tau_nb(tau, soil, nx, ny, i2, j2)) * 0.5;
        }
    }
}

/* smallest valid candidate of one frame (two directions, T0 derivatives d1 d2, spacing h) */
static double frame_candidate(int h1, double s1, double c1, double t1, int h2, double s2, double c2, double t2,
                              double d1, double d2, double tk0, double sk, double h)
{
    double a1 = d1 + s1 * c1 * tk0 / h, b1 = s1 * tk0 * t1 / h;
    double a2 = d2 + s2 * c2 * tk0 / h, b2 = s2 * tk0 * t2 / h;
    double cand = INFINITY;
    if (h1 && h2) {
        double A = a1 * a1 + a2 * a2, B = a1 * b1 + a2 * b2, C = b1 * b1 + b2 * b2 - sk * sk;
        double disc = B * B - A * C;
        double tq = (B + sqrt(disc >= 0 ? disc : 0.0)) / A;
        if (disc >= 0 && s1 * (a1 * tq - b1) >= 0 && s2 * (a2 * tq - b2) >= 0) cand = tq;
    }
    if (h1) { double q = (b1 + s1 * sk) / a1; if (q < cand) cand = q; }
    if (h2) { double q = (b2 + s2 * sk) / a2; if (q < cand) cand = q; }
    return cand;
}

/* boundary nodes: unfactored first-order update from the 8 triangles (axis neighbour A,
 * diagonal neighbour B next to A); T(P) linear on AB, the path straight from P.  Consistent
 * for every direction, also where the opposite neighbours are missing (contract section 4). */
static const int TRI[8][4] = {{1, 0, 0, 1}, {1, 0, 0, -1}, {-1, 0, 0, -1}, {-1, 0, 0, 1},
                              {0, 1, -1, 0}, {0, 1, 1, 0}, {0, -1, 1, 0}, {0, -1, -1, 0}};

static double tri_candidate(const double *tau, const double *t0, const unsigned char *soil, int nx, int ny,
                            int i, int j, double sk, double h)
{
    const double rs2 = 1.0 / sqrt(2.0);
    double best = INFINITY;
    int m;
    for (m = 0; m < 8; m++) {
        int ax = TRI[m][0], ay = TRI[m][1], px = TRI[m][2], py = TRI[m][3];
        double ta = T_nb(tau, t0, soil, nx, ny, i + ax, j + ay);
        double tb = T_nb(tau, t0, soil, nx, ny, i + ax + px, j + ay + py);
        double dl, q;
        if (!isfinite(ta) || !isfinite(tb)) continue;
        dl = tb - ta;
        q = -dl / (sk * h);
        if (q > 0.0 && q < rs2) {
            double lam = q / sqrt(1.0 - q * q);
            double c = ta + lam * dl + sk * h * sqrt(1.0 + lam * lam);
            if (c < best) best = c;
        }
    }
    return best;
}

int s6_eikonal(int nx, int ny, double dh, const double *s, const unsigned char *soil,
               double xs, double ys, double s_src, int order, double tol, int max_sets,
               int stall_sets, double *tau, int *sets_out, double *last_out)
{
    int n = nx * ny, i, j, k, stage, set, sw, d, q;
    static const int SW[4][2] = {{1, 1}, {-1, 1}, {1, -1}, {-1, -1}};
    const double r0 = R0_NODES * dh, hd = dh * sqrt(2.0), rs2 = 1.0 / sqrt(2.0);
    int nd = nx < ny ? nx : ny;
    double *t0 = malloc(sizeof(double) * n), *t0x = malloc(sizeof(double) * n), *t0y = malloc(sizeof(double) * n);
    double *buf = malloc(sizeof(double) * nd);
    unsigned char *fixed = malloc(n), *bnd = malloc(n);
    if (!t0 || !t0x || !t0y || !fixed || !bnd || !buf) {
        free(t0); free(t0x); free(t0y); free(fixed); free(bnd); free(buf);
        return 1;
    }
    for (j = 0; j < ny; j++)
        for (i = 0; i < nx; i++) {
            double dx = (i + 1.0) * dh - xs, dy = (j + 1.0) * dh - ys;
            double r = sqrt(dx * dx + dy * dy);
            k = j * nx + i;
            t0[k] = s_src * r;
            t0x[k] = r > 0 ? s_src * dx / r : 0.0;
            t0y[k] = r > 0 ? s_src * dy / r : 0.0;
            fixed[k] = soil[k] && (r <= r0 * (1 + 1e-12));
            tau[k] = fixed[k] ? 0.5 * (s_src + s[k]) / s_src : INFINITY; /* straight path, trapezoid */
            bnd[k] = soil[k] && !(i > 0 && soil[k - 1] && i < nx - 1 && soil[k + 1] &&
                                   j > 0 && soil[k - nx] && j < ny - 1 && soil[k + nx]);
        }
    for (stage = 1; stage <= (order == 2 ? 2 : 1); stage++) {
        double best = INFINITY;
        int since = 0;
        for (set = 1;; set++) {
            double delta = 0.0;
            for (sw = 0; sw < 4; sw++) {
                int di = SW[sw][0], dj = SW[sw][1];
                for (d = 0; d <= nx + ny - 2; d++) {
                    int ip0 = d - (ny - 1) > 0 ? d - (ny - 1) : 0, ip1 = d < nx - 1 ? d : nx - 1, ip;
                    /* phase 1: candidates from the values at the start of the anti-diagonal */
                    for (ip = ip0, q = 0; ip <= ip1; ip++, q++) {
                        int hx, hy;
                        double sx, cx, txx, sy, cy, tyy, cand, tk0, sk, old, nw;
                        i = di > 0 ? ip : nx - 1 - ip;
                        j = dj > 0 ? d - ip : ny - 1 - (d - ip);
                        k = j * nx + i;
                        buf[q] = tau[k];
                        if (!soil[k] || fixed[k]) continue;
                        tk0 = t0[k];
                        sk = s[k];
                        axis_data(tau, t0, soil, nx, ny, i, j, 1, 0, stage, &hx, &sx, &cx, &txx);
                        axis_data(tau, t0, soil, nx, ny, i, j, 0, 1, stage, &hy, &sy, &cy, &tyy);
                        cand = frame_candidate(hx, sx, cx, txx, hy, sy, cy, tyy, t0x[k], t0y[k], tk0, sk, dh);
                        if (bnd[k]) {
                            int hu, hw;
                            double su, cu, tu, sww, cw, tw, cr;
                            axis_data(tau, t0, soil, nx, ny, i, j, 1, 1, 1, &hu, &su, &cu, &tu);
                            axis_data(tau, t0, soil, nx, ny, i, j, 1, -1, 1, &hw, &sww, &cw, &tw);
                            cr = frame_candidate(hu, su, cu, tu, hw, sww, cw, tw, (t0x[k] + t0y[k]) * rs2,
                                                 (t0x[k] - t0y[k]) * rs2, tk0, sk, hd);
                            if (cr < cand) cand = cr;
                            cr = tri_candidate(tau, t0, soil, nx, ny, i, j, sk, dh) / tk0;
                            if (cr < cand) cand = cr;
                        }
                        old = tau[k];
                        if (stage == 1) nw = cand < old ? cand : old;
                        else nw = isfinite(cand) ? cand : old;
                        if (isfinite(nw) && !isfinite(old)) delta = INFINITY;
                        else if (isfinite(nw) && isfinite(old) && fabs(nw - old) > delta) delta = fabs(nw - old);
                        buf[q] = nw;
                    }
                    /* phase 2: write the anti-diagonal */
                    for (ip = ip0, q = 0; ip <= ip1; ip++, q++) {
                        i = di > 0 ? ip : nx - 1 - ip;
                        j = dj > 0 ? d - ip : ny - 1 - (d - ip);
                        tau[j * nx + i] = buf[q];
                    }
                }
            }
            if (delta < best) { best = delta; since = 0; } else since++;
            if (delta < tol || set >= max_sets || since >= stall_sets) {
                sets_out[stage - 1] = set;
                last_out[stage - 1] = delta;
                break;
            }
        }
    }
    for (k = 0; k < n; k++) if (!soil[k]) tau[k] = INFINITY;
    free(t0); free(t0x); free(t0y); free(fixed); free(bnd); free(buf);
    return 0;
}
