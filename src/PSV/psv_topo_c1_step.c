/*------------------------------------------------------------------------
 *  P6-C1-VORWAERTS-01: one time step on the curvilinear SBP grid, sponge,
 *  discrete energy and norm bound of the energy-scaled operator
 *  (docs/p6_c1_vorwaerts_01_contract.md, section 4).
 *  ----------------------------------------------------------------------*/

#include "fd.h"
#include "psv_topo_c1.h"

#define C1 (9.0 / 8.0)
#define C2 (-1.0 / 24.0)
#define Q1 (9.0 / 16.0)
#define Q2 (-1.0 / 16.0)

/* x stencils, i+1/2 from nodes and node i from half nodes */
#define DX_HALF(f, i) (C1 * ((f)[(i) + 1] - (f)[i]) + C2 * ((f)[(i) + 2] - (f)[(i) - 1]))
#define DX_NODE(f, i) (C1 * ((f)[i] - (f)[(i) - 1]) + C2 * ((f)[(i) + 1] - (f)[(i) - 2]))
#define PX_HALF(f, i) (Q1 * ((f)[i] + (f)[(i) + 1]) + Q2 * ((f)[(i) - 1] + (f)[(i) + 2]))
#define PX_NODE(f, i) (Q1 * ((f)[(i) - 1] + (f)[i]) + Q2 * ((f)[(i) - 2] + (f)[(i) + 1]))

/* out = row k of op applied to the rows of f; rows < split come from alt */
static void eta_op(const struct psv_topo_c1 *g, const struct psv_c1_op *op, int k,
                   double *f, double *alt, int split, double *restrict out) {
	int n = g->nx, len = op->len[k], i, m;
	const double *v = op->v[k];
	const double *in[PSV_C1_WIDTH];
	for (m = 0; m < len; m++) {
		int row = op->first[k] + m;
		in[m] = row < split ? psv_c1_row(g, alt, row) : psv_c1_row(g, f, row);
	}
	if (len >= 4) {
		const double *a = in[0], *b = in[1], *c = in[2], *d = in[3];
		const double va = v[0], vb = v[1], vc = v[2], vd = v[3];
		for (i = 0; i < n; i++) out[i] = va * a[i] + vb * b[i] + vc * c[i] + vd * d[i];
		m = 4;
	} else {
		for (i = 0; i < n; i++) out[i] = 0.0;
		m = 0;
	}
	for (; m < len; m++) {
		const double *a = in[m], va = v[m];
		for (i = 0; i < n; i++) out[i] += va * a[i];
	}
}

/* the same for work arrays that hold only the rows < cross (others are 0) */
static int eta_op_strip(const struct psv_topo_c1 *g, const struct psv_c1_op *op, int k,
                        double *work, double *restrict out) {
	int n = g->nx, i, m, used = 0;
	if (op->first[k] >= g->cross) return 0;
	for (i = 0; i < n; i++) out[i] = 0.0;
	for (m = 0; m < op->len[k] && op->first[k] + m < g->cross; m++) {
		const double *a = psv_c1_row(g, work, op->first[k] + m), va = op->v[k][m];
		for (i = 0; i < n; i++) out[i] += va * a[i];
		used = 1;
	}
	return used;
}

void psv_topo_c1_velocity(struct psv_topo_c1 *g) {
	int n = g->nx, i, j, m;
	double *t = g->line + PSV_C1_PAD, *u = g->line2 + PSV_C1_PAD, rd = 1.0 / g->dh;
	for (m = 0; m < g->cross; m++) {       /* sxy + Px(g Ph sxx) */
		double *q = psv_c1_row(g, g->q1, m), *s = psv_c1_row(g, g->sxy, m), w = g->w_h[m];
		eta_op(g, &g->Ph, m, g->sxx, NULL, 0, t);
		for (i = 0; i < n; i++) t[i] *= -g->ds_i[i] * w;
		for (i = 0; i < n; i++) q[i] = s[i] + PX_HALF(t, i);
	}
	for (j = 0; j < g->cross; j++) {       /* syy + Px(g P sxy) */
		double *q = psv_c1_row(g, g->q2, j), *s = psv_c1_row(g, g->syy, j), w = g->w_r[j];
		eta_op(g, &g->P, j, g->sxy, NULL, 0, t);
		for (i = 0; i < n; i++) t[i] *= -g->ds_h[i] * w;
		for (i = 0; i < n; i++) q[i] = s[i] + PX_NODE(t, i);
	}
	for (j = 0; j < g->nr; j++) {
		double *restrict f = g->kx ? psv_c1_row(g, g->kx, j) : g->line3 + PSV_C1_PAD;
		double *restrict v = psv_c1_row(g, g->vx, j), *b = psv_c1_row(g, g->bx, j), *s = psv_c1_row(g, g->sxx, j);
		eta_op(g, &g->Dm, j, g->sxy, g->q1, g->cross, u);
		if (g->stretched && g->dw_r[j] != 0.0) {
			for (i = 0; i < n; i++) t[i] = (1.0 + g->s_i[i] * g->dw_r[j]) * s[i];
			s = t;
		}
		for (i = 0; i < n; i++) {
			f[i] = rd * DX_HALF(s, i) + u[i];
			v[i] += b[i] * f[i];
		}
	}
	for (m = 0; m < g->nh; m++) {
		double *restrict f = g->ky ? psv_c1_row(g, g->ky, m) : g->line3 + PSV_C1_PAD;
		double *restrict v = psv_c1_row(g, g->vy, m), *b = psv_c1_row(g, g->by, m), *s = psv_c1_row(g, g->sxy, m);
		eta_op(g, &g->Dhm, m, g->syy, g->q2, g->cross, u);
		if (g->stretched && g->dw_h[m] != 0.0) {
			for (i = 0; i < n; i++) t[i] = (1.0 + g->s_h[i] * g->dw_h[m]) * s[i];
			s = t;
		}
		for (i = 0; i < n; i++) {
			f[i] = rd * DX_NODE(s, i) + u[i];
			v[i] += b[i] * f[i];
		}
	}
}

void psv_topo_c1_stress(struct psv_topo_c1 *g) {
	int n = g->nx, i, j, m;
	double *t = g->line + PSV_C1_PAD, *u = g->line2 + PSV_C1_PAD, rd = 1.0 / g->dh;
	for (m = 0; m < g->cross; m++) {
		double *a = psv_c1_row(g, g->a, m), *q = psv_c1_row(g, g->t1, m), w = g->w_h[m];
		eta_op(g, &g->Dh, m, g->vx, NULL, 0, a);
		for (i = 0; i < n; i++) q[i] = -g->ds_i[i] * w * PX_NODE(a, i);
	}
	for (j = 0; j < g->cross; j++) {
		double *b = psv_c1_row(g, g->b, j), *q = psv_c1_row(g, g->t2, j), w = g->w_r[j];
		eta_op(g, &g->D, j, g->vy, NULL, 0, b);
		for (i = 0; i < n; i++) q[i] = -g->ds_h[i] * w * PX_HALF(b, i);
	}
	for (j = 0; j < g->nr; j++) {
		double *v = psv_c1_row(g, g->vx, j), *ey = t;
		double *restrict sx = psv_c1_row(g, g->sxx, j), *restrict sy = psv_c1_row(g, g->syy, j);
		double *restrict exx = g->exx ? psv_c1_row(g, g->exx, j) : g->line3 + PSV_C1_PAD;
		double *restrict eyy = g->eyy ? psv_c1_row(g, g->eyy, j) : g->line4 + PSV_C1_PAD;
		const double *c1 = psv_c1_row(g, g->c11, j), *c2 = psv_c1_row(g, g->c12, j), dw = g->dw_r[j];
		int metric = eta_op_strip(g, &g->P, j, g->t1, u);
		if (j < g->cross) ey = psv_c1_row(g, g->b, j);
		else eta_op(g, &g->D, j, g->vy, NULL, 0, t);
		if (metric || (g->stretched && dw != 0.0)) {
			if (!metric) for (i = 0; i < n; i++) u[i] = 0.0;
			for (i = 0; i < n; i++) {
				double rj = 1.0 / (1.0 + g->s_i[i] * dw);
				exx[i] = rd * DX_NODE(v, i) + u[i] * rj;
				eyy[i] = ey[i] * rj;
				sx[i] += c1[i] * exx[i] + c2[i] * eyy[i];
				sy[i] += c2[i] * exx[i] + c1[i] * eyy[i];
			}
		} else {
			for (i = 0; i < n; i++) {
				exx[i] = rd * DX_NODE(v, i);
				eyy[i] = ey[i];
				sx[i] += c1[i] * exx[i] + c2[i] * eyy[i];
				sy[i] += c2[i] * exx[i] + c1[i] * eyy[i];
			}
		}
	}
	for (m = 0; m < g->nh; m++) {
		double *v = psv_c1_row(g, g->vy, m), *ax = t;
		double *restrict s = psv_c1_row(g, g->sxy, m);
		double *restrict gxy = g->gxy ? psv_c1_row(g, g->gxy, m) : g->line3 + PSV_C1_PAD;
		const double *c = psv_c1_row(g, g->c66, m), dw = g->dw_h[m];
		int metric = eta_op_strip(g, &g->Ph, m, g->t2, u);
		if (m < g->cross) ax = psv_c1_row(g, g->a, m);
		else eta_op(g, &g->Dh, m, g->vx, NULL, 0, t);
		if (metric || (g->stretched && dw != 0.0)) {
			if (!metric) for (i = 0; i < n; i++) u[i] = 0.0;
			for (i = 0; i < n; i++) {
				gxy[i] = rd * DX_HALF(v, i) + (ax[i] + u[i]) / (1.0 + g->s_h[i] * dw);
				s[i] += c[i] * gxy[i];
			}
		} else {
			for (i = 0; i < n; i++) {
				gxy[i] = rd * DX_HALF(v, i) + ax[i];
				s[i] += c[i] * gxy[i];
			}
		}
	}
}

static void damp_row(double *restrict f, const double *sx, double sy, int n) {
	int i, lo = 0, hi = n;
	if (sy == 1.0) {                       /* only the side sponges act */
		for (i = 0; i < n && sx[i] != 1.0; i++) f[i] *= sx[i];
		lo = i;
		for (i = n - 1; i >= lo && sx[i] != 1.0; i--) f[i] *= sx[i];
		return;
	}
	for (i = lo; i < hi; i++) f[i] *= sy * sx[i];
}

void psv_topo_c1_sponge(struct psv_topo_c1 *g) {
	int j;
	for (j = 0; j < g->nr; j++) {
		damp_row(psv_c1_row(g, g->vx, j), g->sp_h, g->sp_r[j], g->nx);
		damp_row(psv_c1_row(g, g->sxx, j), g->sp_i, g->sp_r[j], g->nx);
		damp_row(psv_c1_row(g, g->syy, j), g->sp_i, g->sp_r[j], g->nx);
	}
	for (j = 0; j < g->nh; j++) {
		damp_row(psv_c1_row(g, g->vy, j), g->sp_i, g->sp_rh[j], g->nx);
		damp_row(psv_c1_row(g, g->sxy, j), g->sp_h, g->sp_rh[j], g->nx);
	}
}

void psv_topo_c1_scale_dt(struct psv_topo_c1 *g, double dt) {
	size_t size = (size_t)g->nh * g->stride, k;
	g->dt = dt;
	for (k = 0; k < size; k++) {
		g->bx[k] *= dt; g->by[k] *= dt;
		g->c11[k] *= dt; g->c12[k] *= dt; g->c66[k] *= dt;
	}
}

/* 1/2 s W J C^-1 s and 1/2 v_old W rho J v_new; their sum is conserved by
 * the leapfrog without sponge and source (per DH^2) */
double psv_topo_c1_stress_energy(struct psv_topo_c1 *g) {
	double e = 0.0, row;
	int i, j;
	for (j = 0; j < g->nr; j++) {
		double *x = psv_c1_row(g, g->sxx, j), *y = psv_c1_row(g, g->syy, j);
		double *c1 = psv_c1_row(g, g->c11, j), *c2 = psv_c1_row(g, g->c12, j);
		for (row = 0.0, i = 0; i < g->nx; i++)
			row += (1.0 + g->s_i[i] * g->dw_r[j]) * (c1[i] * (x[i] * x[i] + y[i] * y[i]) - 2.0 * c2[i] * x[i] * y[i])
			     / ((c1[i] - c2[i]) * (c1[i] + c2[i]));
		e += g->H[j] * row;
	}
	for (j = 0; j < g->nh; j++) {
		double *s = psv_c1_row(g, g->sxy, j), *c = psv_c1_row(g, g->c66, j);
		for (row = 0.0, i = 0; i < g->nx; i++) row += (1.0 + g->s_h[i] * g->dw_h[j]) * s[i] * s[i] / c[i];
		e += g->Hh[j] * row;
	}
	return 0.5 * e * g->dt;
}

double psv_topo_c1_kinetic(struct psv_topo_c1 *g, const double *vx_old, const double *vy_old) {
	double e = 0.0, row;
	int i, j;
	size_t off;
	for (j = 0; j < g->nr; j++) {
		double *v = psv_c1_row(g, g->vx, j), *b = psv_c1_row(g, g->bx, j);
		off = (size_t)j * g->stride + PSV_C1_PAD;
		for (row = 0.0, i = 0; i < g->nx; i++) row += v[i] * vx_old[off + i] / b[i];
		e += g->H[j] * row;
	}
	for (j = 0; j < g->nh; j++) {
		double *v = psv_c1_row(g, g->vy, j), *b = psv_c1_row(g, g->by, j);
		off = (size_t)j * g->stride + PSV_C1_PAD;
		for (row = 0.0, i = 0; i < g->nx; i++) row += v[i] * vy_old[off + i] / b[i];
		e += g->Hh[j] * row;
	}
	return 0.5 * e * g->dt;
}

/* ---- Omega = sqrt(|A|_1 |A|_inf), A = (W rho J)^-1/2 W K C^1/2 (J W)^-1/2,
 * from the exact absolute row and column sums (before scale_dt). ---- */
#define SPAN 40
struct sums { double *xx, *yy, *xy, row_max; };

static void root_moduli(const struct psv_topo_c1 *g, int j, int i, double *d, double *o) {
	double c1 = psv_c1_row(g, g->c11, j)[i], c2 = psv_c1_row(g, g->c12, j)[i];
	double p = sqrt(c1 + c2), q = sqrt(c1 - c2);
	*d = 0.5 * (p + q);
	*o = fabs(0.5 * (p - q));
}

double psv_topo_c1_norm_bound(struct psv_topo_c1 *g) {
	static const double cd[4] = {-C2, -C1, C1, C2}, cp[4] = {Q2, Q1, Q1, Q2};
	size_t size = (size_t)g->nh * g->stride, k;
	struct sums s;
	double one = 0.0, rd = 1.0 / g->dh;
	int comp, row, i, c, m, l, n = g->nx;
	s.xx = (double *)calloc(size, sizeof(double));
	s.yy = (double *)calloc(size, sizeof(double));
	s.xy = (double *)calloc(size, sizeof(double));
	s.row_max = 0.0;
	if (!s.xx || !s.yy || !s.xy) err(" PSV_TOPO_C1: allocation of the norm bound failed. ");
	for (comp = 0; comp < 2; comp++) {
		/* comp 0: vx row from sxx (x part, metric) and sxy (Dm);
		 * comp 1: vy row from sxy (x part, metric) and syy (Dhm) */
		const struct psv_c1_op *der = comp ? &g->Dhm : &g->Dm, *mid = comp ? &g->P : &g->Ph;
		const double *W = comp ? g->Hh : g->H, *w = comp ? g->w_r : g->w_h;
		const double *ds = comp ? g->ds_h : g->ds_i, *sf = comp ? g->s_h : g->s_i;
		const double *dw = comp ? g->dw_h : g->dw_r;
		int rows = comp ? g->nh : g->nr, shift = comp ? -2 : -1;
		for (row = 0; row < rows; row++) {
			double *b = psv_c1_row(g, comp ? g->by : g->bx, row);
			int metric = der->first[row] < g->cross;
			for (i = 0; i < n; i++) {
				double left = sqrt(W[row] * b[i]), total = 0.0;
				for (c = 0; c < 4; c++) {
					int ic = i + shift + c, lo = row, hi = row;
					double acc[SPAN];
					if (ic < 0 || ic >= n) continue;
					if (metric) memset(acc, 0, sizeof(acc));
					acc[SPAN / 2] = rd * cd[c] * (1.0 + sf[ic] * dw[row]);
					for (m = 0; metric && m < der->len[row]; m++) {
						int r = der->first[row] + m;
						double f;
						if (r >= g->cross) break;
						f = der->v[row][m] * cp[c] * -ds[ic] * w[r];
						for (l = 0; l < mid->len[r]; l++) {
							int t = mid->first[r] + l;
							acc[t - row + SPAN / 2] += f * mid->v[r][l];
							if (t < lo) lo = t;
							if (t > hi) hi = t;
						}
					}
					for (l = lo; l <= hi; l++) {
						double v = fabs(acc[l - row + SPAN / 2]) * left, jac, d, o;
						if (v == 0.0) continue;
						if (comp == 0) {
							jac = 1.0 + g->s_i[ic] * g->dw_r[l];
							v /= sqrt(jac * g->H[l]);
							root_moduli(g, l, ic, &d, &o);
							psv_c1_row(g, s.xx, l)[ic] += v * d;
							psv_c1_row(g, s.yy, l)[ic] += v * o;
							total += v * (d + o);
						} else {
							jac = 1.0 + g->s_h[ic] * g->dw_h[l];
							v *= sqrt(psv_c1_row(g, g->c66, l)[ic] / (jac * g->Hh[l]));
							psv_c1_row(g, s.xy, l)[ic] += v;
							total += v;
						}
					}
				}
				for (m = 0; m < der->len[row]; m++) {
					int r = der->first[row] + m;
					double v = fabs(der->v[row][m]) * left, d, o;
					if (comp == 0) {
						v *= sqrt(psv_c1_row(g, g->c66, r)[i] / ((1.0 + g->s_h[i] * g->dw_h[r]) * g->Hh[r]));
						psv_c1_row(g, s.xy, r)[i] += v;
						total += v;
					} else {
						v /= sqrt((1.0 + g->s_i[i] * g->dw_r[r]) * g->H[r]);
						root_moduli(g, r, i, &d, &o);
						psv_c1_row(g, s.yy, r)[i] += v * d;
						psv_c1_row(g, s.xx, r)[i] += v * o;
						total += v * (d + o);
					}
				}
				if (total > s.row_max) s.row_max = total;
			}
		}
	}
	for (k = 0; k < size; k++) one = fmax(one, fmax(s.xx[k], fmax(s.yy[k], s.xy[k])));
	free(s.xx); free(s.yy); free(s.xy);
	return sqrt(one * s.row_max);
}
