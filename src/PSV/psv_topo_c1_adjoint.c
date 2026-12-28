/*------------------------------------------------------------------------
 *  P6-C1-GRADIENT-01: objective of one shot and its exact discrete gradient
 *  on the curvilinear SBP grid (docs/p6_c1_gradient_01_contract.md, 2-4).
 *
 *  The reverse run uses the forward kernels.  With the adjoint velocity a
 *  and stress s, the SBP weights W of their rows and the Jacobian J, the
 *  scaled fields b a / W and -C s / (J W) obey the forward step in the
 *  forward order (section 3).  bx, by, c11, c12 and c66 contain DT.
 *  ----------------------------------------------------------------------*/

#include "fd.h"
#include "psv_topo_c1.h"

#define TEXT 512
#define MAX_BYTES 8.0e9        /* checkpoints and records of one process */

/* zeroed */
static double *array(size_t n) {
	double *a = (double *)calloc(n + 1, sizeof(double));
	if (!a) err(" P6-C1 gradient: allocation failed. ");
	return a;
}

/* J = 1/2 sum (w (d - d_obs))^2 over the samples 2..NT and the adjoint source
 * r = w^2 (d - d_obs); d and r: [2 (k NT + n)] = vx and [.. + 1] = vy of
 * receiver k, sample n + 1.  Data with w = 0 are not looked at.  One order of
 * summation for the gradient run and the trial steps; r: zeroed or NULL. */
static double misfit(const struct psv_c1_problem *p, int nt, const double *d, double *r) {
	double sum = 0.0;
	int k, n;
	if (psv_topo_c1_traces) memcpy(psv_topo_c1_traces, d, (size_t)2 * p->ntr * nt * sizeof(double));   /* tests */
	for (k = 0; k < p->ntr; k++) {
		double trace = 0.0;
		for (n = 1; n < nt; n++) {
			size_t at = 2 * ((size_t)k * nt + n);
			double w = p->weight ? p->weight[(size_t)k * nt + n] : 1.0, x = 0.0, y = 0.0;
			if (w == 0.0) continue;
			if (p->ox) x = w * (d[at] - (double)p->ox[k + 1][n + 1]);
			if (p->oy) y = w * (d[at + 1] - (double)p->oy[k + 1][n + 1]);
			trace += x * x + y * y;
			if (r) { r[at] = w * x; r[at + 1] = w * y; }
		}
		sum += trace;
	}
	return 0.5 * sum;
}

static void record(struct psv_topo_c1 *g, const struct psv_c1_shot *s, int nt, int n, double *d) {
	int k;
	for (k = 0; k < s->ntr; k++) {
		size_t at = 2 * ((size_t)k * nt + n - 1);
		psv_topo_c1_pick(g, s, k, &d[at], &d[at + 1]);
	}
}

double psv_topo_c1_objective(const struct psv_c1_problem *p) {
	extern int NT;
	struct psv_topo_c1 grid, *g = &grid;
	struct psv_c1_shot shot;
	double *d = array((size_t)2 * p->ntr * NT), value;
	int n;
	psv_topo_c1_setup_model(g, p->model, p->vs_level, psv_topo_c1_min_frequency(p->acq, p->ishot, p->nsrc), NULL, 0);
	psv_topo_c1_shot_open(&shot, g, p->acq, p->ishot, p->nsrc, p->ntr, NULL);
	for (n = 1; n <= NT; n++) {
		psv_topo_c1_velocity(g);
		psv_topo_c1_surface_force(g, &shot, n);
		psv_topo_c1_finish_step(g, &shot, n);
		record(g, &shot, NT, n, d);
	}
	value = misfit(p, NT, d, NULL);
	psv_topo_c1_shot_close(&shot);
	psv_topo_c1_free(g);
	free(d);
	return value;
}

/* first step of segment k is start(k) + 1 */
static int start(int k, int count, int nt) {
	return (int)((long long)k * nt / count);
}

/* number of segments; aborts if checkpoints and records do not fit */
int psv_topo_c1_segments(const struct psv_topo_c1 *g, int nt) {
	const char *value = getenv("DENISE_PSV_EXACT_SEGMENTS");
	double field = (double)g->nh * g->stride * sizeof(double), need;
	int count, k, longest = 0;
	char text[TEXT];
	if (value && value[0]) {
		char *end = NULL;
		long parsed = strtol(value, &end, 10);
		if (!end || *end || parsed < 1 || parsed > 2147483647L)
			err(" DENISE_PSV_EXACT_SEGMENTS must be a positive integer. ");
		count = parsed > nt ? nt : (int)parsed;
	} else count = max(1, (int)floor(sqrt((double)nt) + 0.5));
	for (k = 0; k < count; k++) longest = max(longest, start(k + 1, count, nt) - start(k, count, nt));
	need = 5.0 * field * ((double)count + longest);
	if (need > MAX_BYTES) {
		snprintf(text, TEXT, " P6-C1 gradient: %d segments of up to %d steps need %.2f GB for checkpoints and records, at most %.2f GB are allowed; change DENISE_PSV_EXACT_SEGMENTS (default: about sqrt(NT)) or use a smaller model. ",
		         count, longest, 1.0e-9 * need, 1.0e-9 * MAX_BYTES);
		err(text);
	}
	return count;
}

/* adds b P^T r / W to the velocities, sample n = 1..NT */
void psv_topo_c1_inject(struct psv_topo_c1 *g, const struct psv_c1_shot *s, const double *r, int n) {
	extern int NT;
	int k, q;
	for (k = 0; k < s->ntr; k++) {
		size_t at = 2 * ((size_t)k * NT + n - 1);
		for (q = 0; q < 4; q++) {
			int j = s->rx[k].j[q], i = s->rx[k].i[q];
			psv_c1_row(g, g->vx, j)[i] += psv_c1_row(g, g->bx, j)[i] * s->rx[k].w[q] * r[at] / g->H[j];
			j = s->ry[k].j[q]; i = s->ry[k].i[q];
			psv_c1_row(g, g->vy, j)[i] += psv_c1_row(g, g->by, j)[i] * s->ry[k].w[q] * r[at + 1] / g->Hh[j];
		}
	}
}

/* sums of products of the scaled adjoint fields and the forward records:
 * [0] sxx exx + syy eyy, [1] sxx eyy + syy exx, [2] sxy gxy, [3] vx kx, [4] vy ky */
static void add_strain(struct psv_topo_c1 *g, double *const f[5], double *const sum[5]) {
	int i, j;
	for (j = 0; j < g->nr; j++) {
		const double *x = psv_c1_row(g, g->sxx, j), *y = psv_c1_row(g, g->syy, j);
		const double *ex = psv_c1_row(g, f[0], j), *ey = psv_c1_row(g, f[1], j);
		double *restrict a = psv_c1_row(g, sum[0], j), *restrict b = psv_c1_row(g, sum[1], j);
		for (i = 0; i < g->nx; i++) {
			a[i] += x[i] * ex[i] + y[i] * ey[i];
			b[i] += x[i] * ey[i] + y[i] * ex[i];
		}
	}
	for (j = 0; j < g->nh; j++) {
		const double *s = psv_c1_row(g, g->sxy, j), *e = psv_c1_row(g, f[2], j);
		double *restrict a = psv_c1_row(g, sum[2], j);
		for (i = 0; i < g->nx; i++) a[i] += s[i] * e[i];
	}
}

static void add_force(struct psv_topo_c1 *g, double *const f[5], double *const sum[5]) {
	int i, j, c;
	for (c = 0; c < 2; c++) for (j = 0; j < (c ? g->nh : g->nr); j++) {
		const double *v = psv_c1_row(g, c ? g->vy : g->vx, j), *k = psv_c1_row(g, f[3 + c], j);
		double *restrict a = psv_c1_row(g, sum[3 + c], j);
		for (i = 0; i < g->nx; i++) a[i] += v[i] * k[i];
	}
}

/* from the sums above to Vp, Vs, rho of the model cells; adds to grad */
void psv_topo_c1_model_gradient(const struct psv_topo_c1 *g, double *const sum[5], double *const grad[3]) {
	int n = g->nx, i, j, m, c;
	double dt = g->dt, *mu, *density;
	size_t size = (size_t)g->nr * n;
	mu = array(size);                       /* dJ/dmu without the c12 part; dJ/drho at fixed moduli */
	density = array(size);
	for (j = 0; j < g->nr; j++) {           /* bx from the density at i and i + 1 */
		const double *a = psv_c1_row(g, sum[3], j), *r = psv_c1_row(g, g->rho, j);
		for (i = 0; i < n; i++) {
			int ip = i + 1 < n ? i + 1 : i;
			double v = -g->H[j] * a[i] / (r[i] + r[ip]);
			density[(size_t)j * n + i] += v;
			density[(size_t)j * n + ip] += v;
		}
	}
	for (m = 0; m < g->nh; m++) {           /* by and c66 from the rows above and below */
		int row[2];
		const double *a = psv_c1_row(g, sum[4], m), *s = psv_c1_row(g, sum[2], m);
		const double *c66 = psv_c1_row(g, g->c66, m), *r1, *r2;
		row[0] = m > 0 ? m - 1 : 0;
		row[1] = m <= g->N ? m : g->N;
		r1 = psv_c1_row(g, g->rho, row[0]);
		r2 = psv_c1_row(g, g->rho, row[1]);
		for (i = 0; i < n; i++) {
			double v = -g->Hh[m] * a[i] / (r1[i] + r2[i]);
			double w = -(1.0 + g->s_h[i] * g->dw_h[m]) * g->Hh[m] * s[i] * c66[i] / (4.0 * dt);
			for (c = 0; c < 2; c++) {
				const double *r = psv_c1_row(g, g->rho, row[c]), *q = psv_c1_row(g, g->vs, row[c]);
				int k;
				density[(size_t)row[c] * n + i] += v;
				for (k = i; k <= i + 1; k++) {
					int ip = k < n ? k : n - 1;
					double one = r[ip] * q[ip] * q[ip];
					mu[(size_t)row[c] * n + ip] += w / (one * one);
				}
			}
		}
	}
	for (j = 0; j < g->nr; j++) {
		const double *c1 = psv_c1_row(g, g->c11, j), *c2 = psv_c1_row(g, g->c12, j);
		const double *a = psv_c1_row(g, sum[0], j), *b = psv_c1_row(g, sum[1], j);
		const double *vp = psv_c1_row(g, g->vp, j), *vs = psv_c1_row(g, g->vs, j), *r = psv_c1_row(g, g->rho, j);
		for (i = 0; i < n; i++) {
			double w = -(1.0 + g->s_i[i] * g->dw_r[j]) * g->H[j] / ((c1[i] - c2[i]) * (c1[i] + c2[i]));
			double g11 = w * (c1[i] * a[i] - c2[i] * b[i]), g12 = w * (c1[i] * b[i] - c2[i] * a[i]);
			double pi = dt * (g11 + g12), shear = mu[(size_t)j * n + i] - 2.0 * dt * g12, node[3], lower;
			size_t k = (size_t)psv_topo_c1_resample(g, j, i, &lower) * n + i;
			node[0] = 2.0 * r[i] * vp[i] * pi;
			node[1] = 2.0 * r[i] * vs[i] * shear;
			node[2] = vp[i] * vp[i] * pi + vs[i] * vs[i] * shear + density[(size_t)j * n + i];
			for (c = 0; c < 3; c++) {
				grad[c][k] += (1.0 - lower) * node[c];
				if (lower > 0.0) grad[c][k + n] += lower * node[c];
			}
		}
	}
	free(mu); free(density);
}

static void use_fields(struct psv_topo_c1 *g, double *const f[5]) {
	g->vx = f[0]; g->vy = f[1]; g->sxx = f[2]; g->syy = f[3]; g->sxy = f[4];
}

/* five fields of one time level or step in a block of such levels */
static void level(double *block, size_t at, size_t size, double *f[5]) {
	int c;
	for (c = 0; c < 5; c++) f[c] = block + (at * 5 + c) * size;
}

/* steps from + 1 .. to; store: records of these steps or NULL; d: data or NULL */
static void forward_run(struct psv_topo_c1 *g, const struct psv_c1_shot *s, int from, int to,
                        double *store, size_t size, double *d) {
	extern int NT;
	double *f[5];
	int n;
	for (n = from + 1; n <= to; n++) {
		if (store) {
			level(store, (size_t)(n - from - 1), size, f);
			g->exx = f[0]; g->eyy = f[1]; g->gxy = f[2]; g->kx = f[3]; g->ky = f[4];
		}
		psv_topo_c1_velocity(g);
		psv_topo_c1_surface_force(g, s, n);
		psv_topo_c1_finish_step(g, s, n);
		if (d) record(g, s, NT, n, d);
	}
	g->exx = g->eyy = g->gxy = g->kx = g->ky = NULL;
}

/* returns J and adds its gradient to grad (dense like the model); report:
 * name of the report file or NULL */
double psv_topo_c1_gradient(const struct psv_c1_problem *p, double *const grad[3], const char *report) {
	extern int NT;
	struct psv_topo_c1 grid, *g = &grid;
	struct psv_c1_shot shot;
	double *forward[5], *reverse[5], *sum[5], *f[5], *d, *r, *check, *store, value;
	size_t size, bytes;
	int count, longest = 0, k, n, c;
	FILE *out = NULL;

	psv_topo_c1_setup_model(g, p->model, p->vs_level, psv_topo_c1_min_frequency(p->acq, p->ishot, p->nsrc), NULL, 0);
	count = psv_topo_c1_segments(g, NT);
	if (report) out = psv_topo_c1_report(g, report);
	psv_topo_c1_shot_open(&shot, g, p->acq, p->ishot, p->nsrc, p->ntr, out);
	if (out) fclose(out);

	size = (size_t)g->nh * g->stride;
	bytes = size * sizeof(double);
	for (k = 0; k < count; k++) longest = max(longest, start(k + 1, count, NT) - start(k, count, NT));
	forward[0] = g->vx; forward[1] = g->vy; forward[2] = g->sxx; forward[3] = g->syy; forward[4] = g->sxy;
	for (c = 0; c < 5; c++) { reverse[c] = array(size); sum[c] = array(size); }
	check = (double *)malloc(5 * bytes * (size_t)count);
	store = (double *)malloc(5 * bytes * (size_t)longest);
	if (!check || !store) err(" P6-C1 gradient: allocation of checkpoints and records failed. ");
	d = array((size_t)2 * p->ntr * NT);
	r = array((size_t)2 * p->ntr * NT);

	for (k = 0; k < count; k++) {
		level(check, (size_t)k, size, f);
		for (c = 0; c < 5; c++) memcpy(f[c], forward[c], bytes);
		forward_run(g, &shot, start(k, count, NT), start(k + 1, count, NT), k == count - 1 ? store : NULL, size, d);
	}
	value = misfit(p, NT, d, r);
	if (!isfinite(value)) err(" P6-C1 gradient: J is not finite: the simulation is unstable or the observed data hold invalid values. ");

	for (k = count - 1; k >= 0; k--) {
		int from = start(k, count, NT), to = start(k + 1, count, NT);
		if (k < count - 1) {
			level(check, (size_t)k, size, f);
			for (c = 0; c < 5; c++) memcpy(forward[c], f[c], bytes);
			forward_run(g, &shot, from, to, store, size, NULL);
			level(check, (size_t)k + 1, size, f);
			for (c = 0; c < 5; c++) if (memcmp(forward[c], f[c], bytes) != 0)
				err(" P6-C1 gradient: the repeated forward run differs from its checkpoint. ");
		}
		use_fields(g, reverse);
		for (n = to; n > from; n--) {
			level(store, (size_t)(n - from - 1), size, f);
			psv_topo_c1_inject(g, &shot, r, n);
			psv_topo_c1_sponge(g);
			add_strain(g, f, sum);
			psv_topo_c1_velocity(g);
			add_force(g, f, sum);
			psv_topo_c1_stress(g);
		}
		use_fields(g, forward);
	}
	psv_topo_c1_model_gradient(g, sum, grad);
	for (c = 0; c < 5; c++) { free(reverse[c]); free(sum[c]); }
	free(check); free(store); free(d); free(r);
	psv_topo_c1_shot_close(&shot);
	psv_topo_c1_free(g);
	return value;
}
