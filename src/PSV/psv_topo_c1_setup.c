/*------------------------------------------------------------------------
 *  P6-C1-VORWAERTS-01: configuration, height profile, grid, material and
 *  sponge (docs/p6_c1_vorwaerts_01_contract.md, sections 2-4; for MODE = 1
 *  docs/p6_c1_gradient_01_contract.md, section 5).
 *  Inside this module x and y are relative to node (1, 1) of the model.
 *  ----------------------------------------------------------------------*/

#include <ctype.h>
#include "fd.h"
#include "psv_topo_c1.h"

#define TEXT 512
#define J_MIN_ALLOWED 0.25
#define SLOPE_FLAT 1.0e-3
#define STRIP_DEFAULT 24.0

static double *array(size_t n) {
	double *a = (double *)calloc(n + 1, sizeof(double));
	if (!a) err(" PSV_TOPO_C1: allocation failed. ");
	return a;
}

void psv_topo_c1_check_config(void) {
	extern int PSV_TOPO_C1, PHYSICS, MODE, L, FDORDER, MAXRELERROR, NPROCX, NPROCY, INVMAT1, READMOD;
	extern int FW, BOUNDARY, FREE_SURF, FREE_SURF_EXACT, FLUID_CONTACT, SH_TOPO_FS, SNAP, SEISMO, N_STREAMER;
	extern int TRKILL, DATA_WEIGHT, GRAD_FORM, QUELLTYPB, TIMELAPSE, GRAVITY, GRAD_METHOD, MODEL_FILTER;
	extern int GRAD_FILTER, OPT_PRECOND, DTINV, NDT, NCOLORS, WRITE_STF, RTM_SHOT, IDX, IDY, PSV_TOPO_DEPTH;
	extern float PSV_TOPO_STRIP, PSV_TOPO_SPONGE_W, PSV_TOPO_SPONGE_RATE, REFREC[4];
	extern char PSV_TOPO_FILE[STRING_SIZE2];
	const char *backend = getenv("DENISE_PSV_BACKEND");
	if (PSV_TOPO_C1 != 0 && PSV_TOPO_C1 != 1)
		err(" P6-C1 record 202 (PSV_TOPO_C1) must be 0 or 1. ");
	if (PSV_TOPO_DEPTH != 0 && PSV_TOPO_DEPTH != 1)
		err(" P6-C1 record 207 (PSV_TOPO_DEPTH) must be 0 or 1. ");
	if (PSV_TOPO_C1 == 0) {
		if (PSV_TOPO_DEPTH != 0)
			err(" P6-C1 record 207 (PSV_TOPO_DEPTH) must be 0 with PSV_TOPO_C1=0. ");
		if (PSV_TOPO_STRIP != 0.0f || PSV_TOPO_SPONGE_W != 0.0f || PSV_TOPO_SPONGE_RATE != 0.0f)
			err(" P6-C1 records 204-206 (PSV_TOPO_STRIP, PSV_TOPO_SPONGE_W, PSV_TOPO_SPONGE_RATE) must be 0 with PSV_TOPO_C1=0. ");
		return;
	}
	if (PHYSICS != 1 || (MODE != 0 && MODE != 1))
		err(" P6-C1 record 202 PSV_TOPO_C1=1 is a forward run or an FWI: PHYSICS=1 and MODE=0 or 1 are required. ");
	if (L != 0) err(" P6-C1 record 202 PSV_TOPO_C1=1 is elastic: L=0 is required. ");
	if (FDORDER != 4 || MAXRELERROR != 0)
		err(" P6-C1 record 202 PSV_TOPO_C1=1 requires FDORDER=4 with Taylor coefficients (MAXRELERROR=0). ");
	if (NPROCX != 1 || NPROCY != 1)
		err(" P6-C1 record 202 PSV_TOPO_C1=1 requires NPROCX=NPROCY=1. ");
	if (INVMAT1 != 1 || READMOD != 1)
		err(" P6-C1 record 202 PSV_TOPO_C1=1 requires INVMAT1=1 and READMOD=1. ");
	if (FW != 0 || BOUNDARY != 0)
		err(" P6-C1 record 202 PSV_TOPO_C1=1 uses its own sponge (records 205-206): FW=0 (no CPML) and BOUNDARY=0 are required. ");
	if (FREE_SURF != 0 || FREE_SURF_EXACT != 0 || FLUID_CONTACT != 0 || SH_TOPO_FS != 0)
		err(" P6-C1 record 202 PSV_TOPO_C1=1 brings its own free surface: FREE_SURF, FREE_SURF_EXACT, FLUID_CONTACT and SH_TOPO_FS must be 0. ");
	if (SNAP != 0 || SEISMO != 1 || N_STREAMER != 0)
		err(" P6-C1 record 202 PSV_TOPO_C1=1 writes vx and vy seismograms only: SNAP=0, SEISMO=1 and N_STREAMER=0 are required. ");
	if (backend && strcmp(backend, "cuda") == 0)
		err(" P6-C1 record 202 PSV_TOPO_C1=1 is not available on the CUDA backend (DENISE_PSV_BACKEND=cuda); use the CPU backend. ");
	if (PSV_TOPO_FILE[0] == '\0') err(" P6-C1 record 203 (PSV_TOPO_FILE) is missing. ");
	if (!(PSV_TOPO_STRIP >= 0.0f)) err(" P6-C1 record 204 (PSV_TOPO_STRIP) must be >= 0. ");
	if (!(PSV_TOPO_SPONGE_W > 0.0f) || !(PSV_TOPO_SPONGE_RATE > 0.0f))
		err(" P6-C1 records 205-206 (PSV_TOPO_SPONGE_W, PSV_TOPO_SPONGE_RATE) must be > 0 with PSV_TOPO_C1=1. ");
	if (PSV_TOPO_DEPTH == 1 && REFREC[2] != 0.0f)
		err(" P6-C1 record 207 PSV_TOPO_DEPTH=1 gives depths below the surface: REFRECY=0 is required. ");
	if (MODE != 1) return;
	/* P6-C1-GRADIENT-01, section 5; workflow parameters: psv_topo_c1_fwi_check_stage */
	if ((TRKILL != 0 && TRKILL != 1) || DATA_WEIGHT != 0)
		err(" P6-C1 gradient: traces can be removed (TRKILL 0 or 1), but data weights are not available: DATA_WEIGHT=0 is required. ");
	if (GRAD_FORM != 2 || QUELLTYPB < 1 || QUELLTYPB > 3)
		err(" P6-C1 gradient: the objective is the sum of squared residuals of the velocities: GRAD_FORM=2 and QUELLTYPB=1 (vx and vy), 2 (vy) or 3 (vx) are required. ");
	if (TIMELAPSE != 0 || GRAVITY != 0)
		err(" P6-C1 gradient: TIMELAPSE=0 and GRAVITY=0 are required. ");
	if (GRAD_METHOD != 1 || MODEL_FILTER != 0 || GRAD_FILTER != 0)
		err(" P6-C1 gradient: GRAD_METHOD=1 (record 90), MODEL_FILTER=0 and GRAD_FILTER=0 are required. ");
	if (OPT_PRECOND != 0)
		err(" P6-C1 gradient: OPT_PRECOND=0 is required (no preconditioner in this package). ");
	if (DTINV != 1 || NDT != 1)
		err(" P6-C1 gradient: every time sample is used: DTINV=1 and NDT=1 are required. ");
	if (NCOLORS != 1)
		err(" P6-C1 gradient: one process is required (no shot groups, NCOLORS=1). ");
	if (WRITE_STF != 0 || RTM_SHOT != 0)
		err(" P6-C1 gradient: neither the source signal nor an image per shot is written: WRITE_STF=0 and RTM_SHOT=0 are required. ");
	if (IDX != 1 || IDY != 1)
		err(" P6-C1 gradient: the result models are written for every cell: IDX=1 and IDY=1 are required. ");
}

/* spline value and slope; ps holds h first, s after setup */
static double spline(const struct psv_topo_c1 *g, double x, double *slope) {
	int lo = 0, hi = g->np - 1, k;
	double h, a, b;
	if (x <= g->px[0]) { if (slope) *slope = 0.0; if (x < g->px[0]) return g->ps[0]; }
	if (x > g->px[hi]) { if (slope) *slope = 0.0; return g->ps[hi]; }
	while (hi - lo > 1) { k = (hi + lo) / 2; if (g->px[k] > x) hi = k; else lo = k; }
	h = g->px[hi] - g->px[lo];
	a = (g->px[hi] - x) / h;
	b = (x - g->px[lo]) / h;
	if (slope) *slope = (g->ps[hi] - g->ps[lo]) / h
		+ ((3.0 * b * b - 1.0) * g->pm[hi] - (3.0 * a * a - 1.0) * g->pm[lo]) * h / 6.0;
	return a * g->ps[lo] + b * g->ps[hi]
		+ ((a * a * a - a) * g->pm[lo] + (b * b * b - b) * g->pm[hi]) * h * h / 6.0;
}

double psv_topo_c1_surface(const struct psv_topo_c1 *g, double x, double *slope) {
	return spline(g, x, slope);
}

static double curvature(const struct psv_topo_c1 *g, double x) {
	int lo = 0, hi = g->np - 1, k;
	double b, slope, second;
	if (x < g->px[0] || x > g->px[hi]) return 0.0;
	while (hi - lo > 1) { k = (hi + lo) / 2; if (g->px[k] > x) hi = k; else lo = k; }
	b = (x - g->px[lo]) / (g->px[hi] - g->px[lo]);
	second = (1.0 - b) * g->pm[lo] + b * g->pm[hi];
	spline(g, x, &slope);
	return fabs(second) / pow(1.0 + slope * slope, 1.5);
}

static void read_profile(struct psv_topo_c1 *g, const char *path) {
	FILE *fp = fopen(path, "r");
	char line[TEXT], text[TEXT], rest[8];
	int cap = 0, n = 0, k;
	double x, h, *u, p, sig;
	double xmax = (g->nx - 1) * g->dh;
	if (!fp) { snprintf(text, TEXT, " P6-C1 PSV_TOPO_FILE could not be opened: %s ", path); err(text); }
	g->px = g->ps = NULL;
	while (fgets(line, TEXT, fp)) {
		char *q = line;
		while (isspace((unsigned char)*q)) q++;
		if (*q == '#' || *q == '\0') continue;
		k = sscanf(q, "%lf %lf %7s", &x, &h, rest);
		if (k != 2 || !isfinite(x) || !isfinite(h)) {
			snprintf(text, TEXT, " P6-C1 PSV_TOPO_FILE: data line %d does not hold two finite numbers (x, h). ", n + 1);
			err(text);
		}
		if (n == cap) {
			cap = cap ? 2 * cap : 256;
			g->px = (double *)realloc(g->px, (size_t)cap * sizeof(double));
			g->ps = (double *)realloc(g->ps, (size_t)cap * sizeof(double));
			if (!g->px || !g->ps) err(" PSV_TOPO_C1: allocation of the profile failed. ");
		}
		x -= g->dh;                 /* node 1 lies at x = DH */
		if (n && x <= g->px[n - 1]) {
			snprintf(text, TEXT, " P6-C1 PSV_TOPO_FILE: x must increase strictly (data line %d). ", n + 1);
			err(text);
		}
		g->px[n] = x;
		g->ps[n++] = h;
	}
	fclose(fp);
	if (n < 3) err(" P6-C1 PSV_TOPO_FILE needs at least 3 points. ");
	if (g->px[0] > 1.0e-6 * g->dh || g->px[n - 1] < xmax - 1.0e-6 * g->dh) {
		snprintf(text, TEXT, " P6-C1 PSV_TOPO_FILE covers x = %.6g .. %.6g m, but the model needs %.6g .. %.6g m; the profile is not extended. ",
		         g->px[0] + g->dh, g->px[n - 1] + g->dh, g->dh, xmax + g->dh);
		err(text);
	}
	g->np = n;
	/* natural cubic spline */
	g->pm = array((size_t)n);
	u = array((size_t)n);
	for (k = 1; k < n - 1; k++) {
		sig = (g->px[k] - g->px[k - 1]) / (g->px[k + 1] - g->px[k - 1]);
		p = sig * g->pm[k - 1] + 2.0;
		g->pm[k] = (sig - 1.0) / p;
		u[k] = (g->ps[k + 1] - g->ps[k]) / (g->px[k + 1] - g->px[k])
		     - (g->ps[k] - g->ps[k - 1]) / (g->px[k] - g->px[k - 1]);
		u[k] = (6.0 * u[k] / (g->px[k + 1] - g->px[k - 1]) - sig * u[k - 1]) / p;
	}
	g->pm[n - 1] = 0.0;
	for (k = n - 2; k >= 0; k--) g->pm[k] = g->pm[k] * g->pm[k + 1] + u[k];
	free(u);
}

/* highest point of the profile over the model; ps, pm: from h(x) to s(x) = h_max - h(x) */
static void level_profile(struct psv_topo_c1 *g) {
	double top = -INFINITY, c, xe = (g->nx - 1) * g->dh;
	int i;
	for (i = 0; i < g->np; i++)
		if (g->px[i] >= -1e-9 * g->dh && g->px[i] <= xe + 0.5 * g->dh && g->ps[i] > top) top = g->ps[i];
	for (i = 0; i < 2 * g->nx; i++) {
		c = spline(g, 0.5 * i * g->dh, NULL);
		if (c > top) top = c;
	}
	g->h_max = top;
	for (i = 0; i < g->np; i++) { g->ps[i] = top - g->ps[i]; g->pm[i] = -g->pm[i]; }
}

/* P6-C1-OBERFLAECHE-01, record 207: y of the model from the y column of the
 * source and receiver files, x in the coordinates of these files */
double psv_topo_c1_file_y(double x, double y) {
	extern int PSV_TOPO_C1, PSV_TOPO_DEPTH, NX;
	extern float DH;
	extern char PSV_TOPO_FILE[STRING_SIZE2];
	static struct psv_topo_c1 profile;
	char text[TEXT];
	if (PSV_TOPO_C1 != 1 || PSV_TOPO_DEPTH != 1) return y;
	if (!(y >= 0.0)) {
		snprintf(text, TEXT, " P6-C1 record 207 PSV_TOPO_DEPTH=1: depth %.6g m of a source or receiver at x = %.6g m; the depth below the surface must be >= 0. ", y, x);
		err(text);
	}
	if (!profile.px) {
		profile.nx = NX;
		profile.dh = (double)DH;
		read_profile(&profile, PSV_TOPO_FILE);
		level_profile(&profile);
	}
	return profile.dh + spline(&profile, x - profile.dh, NULL) + y;
}

/* the same for a source, which is kept as float32: rounded downwards into the
 * ground, so that a depth of exactly DH is not lost. Without record 207 y is a
 * float32 already and stays as it is. */
float psv_topo_c1_source_y(double x, double y) {
	double exact = psv_topo_c1_file_y(x, y);
	float stored = (float)exact;
	return (double)stored < exact ? nextafterf(stored, INFINITY) : stored;
}

static double wfun(const struct psv_topo_c1 *g, double eta, double *dw) {
	double q = eta / g->eta_d;
	if (eta >= g->eta_d) { if (dw) *dw = 0.0; return 0.0; }
	if (dw) *dw = -6.0 * eta / (g->eta_d * g->eta_d) * (1.0 - q);
	return (1.0 - q) * (1.0 - q) * (1.0 + 2.0 * q);
}

double psv_topo_c1_eta(const struct psv_topo_c1 *g, double x, double y) {
	double lo = 0.0, hi = g->N * g->dh, s = spline(g, x, NULL), mid;
	int k;
	for (k = 0; k < 100; k++) {        /* y grows strictly with eta (J > 0) */
		mid = 0.5 * (lo + hi);
		if (mid + s * wfun(g, mid, NULL) > y) hi = mid; else lo = mid;
	}
	return 0.5 * (lo + hi);
}

/* distance to the surface; negative above it */
double psv_topo_c1_normal_depth(const struct psv_topo_c1 *g, double x, double y) {
	double d = y - spline(g, x, NULL), best, r, xx, yy;
	int k, n = 400;
	if (d <= 0.0) return d;
	best = d;
	for (k = -n; k <= n; k++) {
		xx = x + d * k / n;
		yy = spline(g, xx, NULL);
		r = hypot(xx - x, yy - y);
		if (r < best) best = r;
	}
	return best;
}

static void geometry(struct psv_topo_c1 *g, double lambda_s) {
	extern float PSV_TOPO_STRIP;
	int i, j, m, n = g->nx;
	double curv = 0.0, xe = (n - 1) * g->dh, zone;
	char text[TEXT];
	g->s_i = array(n); g->s_h = array(n); g->ds_i = array(n); g->ds_h = array(n);
	level_profile(g);
	g->s_max = g->slope_max = 0.0;
	for (i = 0; i < n; i++) {
		g->s_i[i] = spline(g, i * g->dh, &g->ds_i[i]);
		g->s_h[i] = spline(g, (i + 0.5) * g->dh, &g->ds_h[i]);
		if (g->s_i[i] < 0.0) g->s_i[i] = 0.0;       /* round-off at the highest point */
		if (g->s_h[i] < 0.0) g->s_h[i] = 0.0;
		g->s_max = fmax(g->s_max, fmax(g->s_i[i], g->s_h[i]));
		g->slope_max = fmax(g->slope_max, fmax(fabs(g->ds_i[i]), fabs(g->ds_h[i])));
		curv = fmax(curv, fmax(curvature(g, i * g->dh), curvature(g, (i + 0.5) * g->dh)));
	}
	g->radius_min = curv > 0.0 ? 1.0 / curv : INFINITY;
	g->eta_d = PSV_TOPO_STRIP > 0.0f ? (double)PSV_TOPO_STRIP : fmax(STRIP_DEFAULT, 4.0 * g->s_max);
	if (g->eta_d > g->N * g->dh - g->sponge_w + 1e-9 * g->dh) {
		snprintf(text, TEXT, " P6-C1: the strip (%.6g m) reaches into the bottom sponge, which begins at %.6g m; deepen the model or reduce record 204 or 205. ",
		         g->eta_d, g->N * g->dh - g->sponge_w);
		err(text);
	}
	g->eta_r = array(g->nr); g->w_r = array(g->nr); g->dw_r = array(g->nr);
	g->eta_h = array(g->nh); g->w_h = array(g->nh); g->dw_h = array(g->nh);
	g->cross = 0;
	g->j_min = 1.0;
	for (j = 0; j < g->nr; j++) {
		g->eta_r[j] = j * g->dh;
		g->w_r[j] = wfun(g, g->eta_r[j], &g->dw_r[j]);
		if (g->w_r[j] != 0.0) g->cross = max(g->cross, j + 1);
		g->j_min = fmin(g->j_min, 1.0 + g->s_max * g->dw_r[j]);
	}
	for (m = 0; m < g->nh; m++) {
		g->eta_h[m] = m == 0 ? 0.0 : (m == g->N + 1 ? g->N * g->dh : (m - 0.5) * g->dh);
		g->w_h[m] = wfun(g, g->eta_h[m], &g->dw_h[m]);
		if (g->w_h[m] != 0.0) g->cross = max(g->cross, m + 1);
		g->j_min = fmin(g->j_min, 1.0 + g->s_max * g->dw_h[m]);
	}
	if (g->slope_max == 0.0) g->cross = 0;
	g->stretched = g->s_max > 0.0;
	if (g->j_min < J_MIN_ALLOWED) {
		snprintf(text, TEXT, " P6-C1: smallest Jacobian %.4f is below %.2f; the strip (%.6g m) is too shallow for a relief of %.6g m, increase record 204. ",
		         g->j_min, J_MIN_ALLOWED, g->eta_d, g->s_max);
		err(text);
	}
	zone = g->sponge_w + lambda_s;
	if (2.0 * g->sponge_w >= xe) err(" P6-C1: the side sponges (record 205) cover the whole model. ");
	for (i = 0; i < n; i++) {
		double x = i * g->dh;
		if ((x <= zone || x >= xe - zone) && fmax(fabs(g->ds_i[i]), fabs(g->ds_h[i])) > SLOPE_FLAT) {
			snprintf(text, TEXT, " P6-C1: the surface must be level (slope <= %.0e) in the side sponge and one S wavelength at the lowest frequency of the sources and filters (%.6g m) before it; slope %.4g at x = %.6g m. ",
			         SLOPE_FLAT, lambda_s, fabs(g->ds_h[i]) > fabs(g->ds_i[i]) ? g->ds_h[i] : g->ds_i[i], x + g->dh);
			err(text);
		}
	}
}

/* R: one model column to the depth y of a node.  Rows above the surface are
 * never used.  Returns the upper row and the weight of the lower one. */
static int resample_weights(const struct psv_topo_c1 *g, double y, double s, double *b) {
	double f = y / g->dh;
	int j0 = (int)floor(f);
	if (fabs(f - floor(f + 0.5)) < 1.0e-9) { j0 = (int)floor(f + 0.5); *b = 0.0; }
	else *b = f - j0;
	if (*b > 0.0 && j0 * g->dh < s - 1.0e-9 * g->dh) { j0++; *b = 0.0; }
	if (j0 < 0 || j0 > g->N || (*b > 0.0 && j0 + 1 > g->N))
		err(" P6-C1: a grid node lies outside the model. ");
	return j0;
}

/* model row (0-based) and lower weight of stress node (j, i) */
int psv_topo_c1_resample(const struct psv_topo_c1 *g, int j, int i, double *b) {
	return resample_weights(g, g->eta_r[j] + g->s_i[i] * g->w_r[j], g->s_i[i], b);
}

void psv_topo_c1_model(float **vp, float **vs, float **rho, double *model[3]) {
	extern int NX, NY;
	float **f[3];
	int c, i, j;
	f[0] = vp; f[1] = vs; f[2] = rho;
	for (c = 0; c < 3; c++) {
		model[c] = array((size_t)NX * NY);
		for (j = 0; j < NY; j++) for (i = 0; i < NX; i++) model[c][(size_t)j * NX + i] = f[c][j + 1][i + 1];
	}
}

void psv_topo_c1_model_free(double *model[3]) {
	int c;
	for (c = 0; c < 3; c++) free(model[c]);
}

/* returns 0 in a trial run if the soil is not admissible */
static int material(struct psv_topo_c1 *g, double *const model[3], int trial) {
	int i, j, m, ip, n = g->nx;
	size_t size = (size_t)g->nh * g->stride;
	char text[TEXT];
	g->vp = array(size); g->vs = array(size); g->rho = array(size);
	g->bx = array(size); g->by = array(size);
	g->c11 = array(size); g->c12 = array(size); g->c66 = array(size);
	g->vp_max = 0.0;
	for (j = 0; j < g->nr; j++) {
		double *p = psv_c1_row(g, g->vp, j), *q = psv_c1_row(g, g->vs, j), *r = psv_c1_row(g, g->rho, j);
		double *c1 = psv_c1_row(g, g->c11, j), *c2 = psv_c1_row(g, g->c12, j);
		for (i = 0; i < n; i++) {
			double b;
			size_t k = (size_t)psv_topo_c1_resample(g, j, i, &b) * n + i;
			p[i] = model[0][k]; q[i] = model[1][k]; r[i] = model[2][k];
			if (b > 0.0) {
				p[i] = (1.0 - b) * p[i] + b * model[0][k + n];
				q[i] = (1.0 - b) * q[i] + b * model[1][k + n];
				r[i] = (1.0 - b) * r[i] + b * model[2][k + n];
			}
			if (!(q[i] > 0.0) || !(r[i] > 0.0) || !(p[i] > q[i]) || !isfinite(p[i]) || !isfinite(r[i])) {
				if (trial) return 0;
				snprintf(text, TEXT, " P6-C1: the soil needs Vs > 0, rho > 0 and Vp > Vs; found Vp %.6g, Vs %.6g, rho %.6g at column %d, depth %.6g m. ",
				         p[i], q[i], r[i], i + 1, g->eta_r[j] + g->s_i[i] * g->w_r[j]);
				err(text);
			}
			if (p[i] > g->vp_max) g->vp_max = p[i];
			c1[i] = r[i] * p[i] * p[i];
			c2[i] = c1[i] - 2.0 * r[i] * q[i] * q[i];
		}
	}
	for (j = 0; j < g->nr; j++) {
		double *r = psv_c1_row(g, g->rho, j), *b = psv_c1_row(g, g->bx, j);
		for (i = 0; i < n; i++) {
			ip = i + 1 < n ? i + 1 : i;
			b[i] = 1.0 / (0.5 * (r[i] + r[ip]) * (1.0 + g->s_h[i] * g->dw_r[j]));
		}
	}
	for (m = 0; m < g->nh; m++) {
		int up = m > 0 ? m - 1 : 0, dn = m <= g->N ? m : g->N;
		double *r1 = psv_c1_row(g, g->rho, up), *r2 = psv_c1_row(g, g->rho, dn);
		double *q1 = psv_c1_row(g, g->vs, up), *q2 = psv_c1_row(g, g->vs, dn);
		double *b = psv_c1_row(g, g->by, m), *c = psv_c1_row(g, g->c66, m);
		for (i = 0; i < n; i++) {
			ip = i + 1 < n ? i + 1 : i;
			b[i] = 1.0 / (0.5 * (r1[i] + r2[i]) * (1.0 + g->s_i[i] * g->dw_h[m]));
			c[i] = 4.0 / (1.0 / (r1[i] * q1[i] * q1[i]) + 1.0 / (r1[ip] * q1[ip] * q1[ip])
			            + 1.0 / (r2[i] * q2[i] * q2[i]) + 1.0 / (r2[ip] * q2[ip] * q2[ip]));
		}
	}
	return 1;
}

static double damp(double d, double w) {
	double q = (w - d) / w;
	return q <= 0.0 ? 0.0 : (q >= 1.0 ? 1.0 : q * q);
}

static void sponge(struct psv_topo_c1 *g) {
	extern float DT;
	int i, j;
	double a = g->sponge_rate * (double)DT, xe = (g->nx - 1) * g->dh, ye = g->N * g->dh, x;
	g->sp_i = array(g->nx); g->sp_h = array(g->nx); g->sp_r = array(g->nr); g->sp_rh = array(g->nh);
	for (i = 0; i < g->nx; i++) {
		x = i * g->dh;
		g->sp_i[i] = exp(-a * fmax(damp(x, g->sponge_w), damp(xe - x, g->sponge_w)));
		x += 0.5 * g->dh;
		g->sp_h[i] = exp(-a * fmax(damp(x, g->sponge_w), damp(xe - x, g->sponge_w)));
	}
	for (j = 0; j < g->nr; j++) g->sp_r[j] = exp(-a * damp(ye - g->eta_r[j], g->sponge_w));
	for (j = 0; j < g->nh; j++) g->sp_rh[j] = exp(-a * damp(ye - g->eta_h[j], g->sponge_w));
}

void psv_topo_c1_setup(struct psv_topo_c1 *g, float **vp, float **vs, float **rho, double fc_min, FILE *fp) {
	double *model[3];
	psv_topo_c1_model(vp, vs, rho, model);
	psv_topo_c1_setup_model(g, model, 0.0, fc_min, fp, 0);
	psv_topo_c1_model_free(model);
}

int psv_topo_c1_setup_model(struct psv_topo_c1 *g, double *const model[3], double vs_level, double fc_min, FILE *fp, int trial) {
	extern int NX, NY;
	extern float DH, DT, PSV_TOPO_SPONGE_W, PSV_TOPO_SPONGE_RATE;
	extern char PSV_TOPO_FILE[STRING_SIZE2];
	size_t field, k;
	double vs_max = vs_level;
	char text[TEXT];
	memset(g, 0, sizeof(*g));
	g->nx = NX; g->N = NY - 1; g->nr = NY; g->nh = NY + 1;
	g->stride = NX + 2 * PSV_C1_PAD;
	g->dh = (double)DH;
	g->sponge_w = (double)PSV_TOPO_SPONGE_W;
	g->sponge_rate = (double)PSV_TOPO_SPONGE_RATE;
	psv_c1_sbp_build(g);
	if (vs_max <= 0.0) for (k = 0; k < (size_t)NX * NY; k++) if (model[1][k] > vs_max) vs_max = model[1][k];
	read_profile(g, PSV_TOPO_FILE);
	geometry(g, vs_max / fc_min);
	if (!material(g, model, trial)) { psv_topo_c1_free(g); return 0; }
	sponge(g);
	field = (size_t)g->nh * g->stride;
	g->vx = array(field); g->vy = array(field);
	g->sxx = array(field); g->syy = array(field); g->sxy = array(field);
	field = (size_t)(g->cross + 1) * g->stride;
	g->q1 = array(field); g->q2 = array(field); g->a = array(field); g->b = array(field);
	g->t1 = array(field); g->t2 = array(field);
	g->line = array(g->stride); g->line2 = array(g->stride);
	g->line3 = array(g->stride); g->line4 = array(g->stride);
	g->omega = psv_topo_c1_norm_bound(g);
	g->dt_max = fmin(0.45 * g->dh / g->vp_max, 1.8 / g->omega);
	if (fp) {
		fprintf(fp, "\n **Message from psv_topo_c1 (P6-C1, records 202-207):\n");
		fprintf(fp, " height profile %s, %d points, highest point %.6f m in model row 1\n", PSV_TOPO_FILE, g->np, g->h_max);
		fprintf(fp, " relief %.6f m, largest slope %.3f degrees, smallest radius of curvature %.6g m\n",
		        g->s_max, atan(g->slope_max) * 180.0 / PI, g->radius_min);
		fprintf(fp, " strip %.6g m, smallest Jacobian %.6f, norm bound %.10g 1/s\n", g->eta_d, g->j_min, g->omega);
		fprintf(fp, " admissible DT %.10e s, DT %.10e s\n", g->dt_max, (double)DT);
		if (g->radius_min < 6.0 * g->dh)
			fprintf(fp, " WARNING: smallest radius of curvature is below 6 DH; the surface is not resolved.\n");
		fflush(fp);
	}
	if ((double)DT > g->dt_max * (1.0 + 1.0e-6)) {
		if (trial) { psv_topo_c1_free(g); return 0; }
		snprintf(text, TEXT, " P6-C1: DT = %.8e s exceeds the admissible time step %.8e s of the curvilinear grid; reduce DT. ",
		         (double)DT, g->dt_max);
		err(text);
	}
	psv_topo_c1_scale_dt(g, (double)DT);
	return 1;
}

void psv_topo_c1_free(struct psv_topo_c1 *g) {
	double *all[] = {g->px, g->ps, g->pm, g->s_i, g->s_h, g->ds_i, g->ds_h, g->eta_r, g->eta_h, g->w_r, g->w_h,
		g->dw_r, g->dw_h, g->vp, g->vs, g->rho, g->bx, g->by, g->c11, g->c12, g->c66, g->sp_i, g->sp_h, g->sp_r,
		g->sp_rh, g->vx, g->vy, g->sxx, g->syy, g->sxy, g->q1, g->q2, g->a, g->b, g->t1, g->t2,
		g->line, g->line2, g->line3, g->line4};
	size_t k;
	for (k = 0; k < sizeof(all) / sizeof(all[0]); k++) free(all[k]);
	psv_c1_sbp_free(g);
}
