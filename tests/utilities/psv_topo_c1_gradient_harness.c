/* P6-C1-GRADIENT-01 harness: calls the functions of the program with FP64
 * models and returns unrounded values.
 *
 * usage: psv_topo_c1_gradient_harness TASK NX NY DH DT NT STRIP WIDTH RATE NSRC NTR
 * input in the current directory: models.f64 (K blocks of Vp, Vs, rho, each
 * NY x NX; block 0 is the base model), sources.f64 (x, y, fc, type, angle,
 * amplitude per shot),
 * observed.f32 (shot, vx/vy, receiver, sample), receiver.dat, topo/profile.txt
 *   objective  J of every block -> objective.f64, traces -> traces.f64
 *   gradient   J and gradient of block 0 -> objective.f64, gradient.f64, traces.f64
 *   tangent    linearized data of block 0 in the directions of the blocks 1.. ->
 *              traces.f64; the tangent run is written out here
 *   dots       dot products of one time step, of the material map and of the
 *              sampling at the receivers of shot 1
 * traces: block, shot, receiver, sample, vx/vy.  Prints one JSON object.
 *
 * With a file select.txt (P6-C1-DATENWEG-01) the data of every shot are chosen
 * by the function of the program: TIME_FILT ORDER FC_START FC_END TIMEWIN GAMMA
 * TWIN- TWIN+ OFFSET_MUTE OFFSETC TRKILL QUELLTYPB; picks<shot>.dat, kill.dat.
 * Then also written: used.f32, what the objective uses (observed data as in
 * observed.f32, then the source signal of every shot), separate.f32, the same
 * from own calls of apply_tdfilt. */

#include "fd.h"
#include "globvar.h"
#include "psv_topo_c1.h"

FILE *FP;
int MYID = 0;

static struct psv_topo_c1 grid, *g = &grid;
static struct acq q;
static double *models, *shots;
static float **ox[64], **oy[64], **signals[64];
static double *weight[64];
static int blocks, nsrc, ntr;
static size_t cells;

static unsigned long long state = 88172645463325252ULL;
static double uniform(void) {
	state ^= state << 13; state ^= state >> 7; state ^= state << 17;
	return (double)(state >> 11) / 9007199254740992.0 * 2.0 - 1.0;
}
static void *load(const char *name, size_t *bytes) {
	FILE *fp = fopen(name, "rb");
	void *a;
	if (!fp) err("input file");
	fseek(fp, 0, SEEK_END); *bytes = (size_t)ftell(fp); rewind(fp);
	a = malloc(*bytes + 1);
	if (!a || fread(a, 1, *bytes, fp) != *bytes) err("input file");
	fclose(fp);
	return a;
}
static void save(const char *name, const double *a, size_t n) {
	FILE *fp = fopen(name, "wb");
	if (!fp || fwrite(a, sizeof(double), n, fp) != n || fclose(fp)) err("output file");
}
static double *zeros(size_t n) {
	double *a = calloc(n + 1, sizeof(double));
	if (!a) err("memory");
	return a;
}
static void set_shot(int s) {
	int k;
	for (k = 1; k <= 8; k++) q.srcpos[k][s] = 0.0f;
	q.srcpos[1][s] = shots[6 * (s - 1)]; q.srcpos[2][s] = shots[6 * (s - 1) + 1];
	q.srcpos[5][s] = shots[6 * (s - 1) + 2]; q.srcpos[8][s] = shots[6 * (s - 1) + 3];
	q.srcpos[7][s] = shots[6 * (s - 1) + 4]; q.srcpos[6][s] = shots[6 * (s - 1) + 5];
}
static struct psv_c1_problem problem(int block, int shot) {
	struct psv_c1_problem p;
	size_t k;
	int c;
	memset(&p, 0, sizeof(p));
	for (c = 0; c < 3; c++) p.model[c] = models + ((size_t)block * 3 + c) * cells;
	for (k = 0; k < cells; k++) p.vs_level = fmax(p.vs_level, models[cells + k]);
	p.acq = &q; p.ishot = shot; p.nsrc = nsrc; p.ntr = ntr;
	p.ox = QUELLTYPB == 2 ? NULL : ox[shot]; p.oy = QUELLTYPB == 3 ? NULL : oy[shot];
	p.weight = weight[shot]; q.signals = signals[shot];
	return p;
}

static void append(FILE *fp, float **a, int rows) {
	int k;
	for (k = 1; k <= rows; k++) if (fwrite(&a[k][1], sizeof(float), NT, fp) != (size_t)NT) err("output file");
}
/* filter, window, mutes and component as in the inversion */
static void select_data(FILE *in) {
	FILE *used = fopen("used.f32", "wb"), *separate = fopen("separate.f32", "wb");
	float **own_signals[64];
	int s, k;
	if (fscanf(in, "%d %d %f %f %d %f %f %f %d %f %d %d", &TIME_FILT, &ORDER, &FC_START, &FC_END, &TIMEWIN, &GAMMA,
	           &TWLENGTH_MINUS, &TWLENGTH_PLUS, &OFFSET_MUTE, &OFFSETC, &TRKILL, &QUELLTYPB) != 12) err("select.txt");
	MODE = 1;
	strcpy(PICKS_FILE, "picks"); strcpy(TRKILL_FILE, "kill.dat");
	psv_topo_c1_select_check(1, &q, nsrc, ntr);
	for (s = 1; s <= nsrc; s++) {
		struct psv_c1_problem p;
		float **own[3], **from[3], **local = matrix(1, 8, 1, 1);
		for (k = 1; k <= 8; k++) local[k][1] = q.srcpos[k][s];
		signals[s] = wavelet(local, 1, s);
		from[0] = ox[s]; from[1] = oy[s]; from[2] = signals[s];
		for (k = 0; k < 3; k++) {
			int rows = k < 2 ? ntr : 1;
			own[k] = matrix(1, rows, 1, NT);
			memcpy(&own[k][1][1], &from[k][1][1], (size_t)rows * NT * sizeof(float));
			if (TIME_FILT) apply_tdfilt(own[k], rows, NT, ORDER, FC_END, FC_START);
		}
		p = problem(0, s);
		psv_topo_c1_select_shot(&p, 1);
		weight[s] = p.weight;
		own_signals[s] = own[2];
		for (k = 0; k < 2; k++) { append(used, from[k], ntr); append(separate, own[k], ntr); }
	}
	for (s = 1; s <= nsrc; s++) { append(used, signals[s], 1); append(separate, own_signals[s], 1); }
	fclose(in); fclose(used); fclose(separate);
}

/* rows of the five fields vx, vy, sxx, syy, sxy or c11, c12, c66, bx, by */
static int rows(int c) { return c == 1 || c == 4 ? g->nh : g->nr; }
static int crows(int c) { return c == 2 || c == 4 ? g->nh : g->nr; }
#define AT(f, j, i) psv_c1_row(g, f, j)[i]

/* linearized material map: directions of the cells -> c11, c12, c66, bx, by */
static void material_tangent(const double *dm, double *dc[5]) {
	int n = g->nx, i, j, m, c, a, k;
	double *d[4], dt = g->dt;
	for (c = 0; c < 4; c++) d[c] = zeros((size_t)g->nr * n);   /* Vp, Vs, rho, mu at the nodes */
	for (j = 0; j < g->nr; j++) for (i = 0; i < n; i++) {
		double b, vp = AT(g->vp, j, i), vs = AT(g->vs, j, i), rho = AT(g->rho, j, i), x[3], dpi;
		size_t row = (size_t)psv_topo_c1_resample(g, j, i, &b), at = (size_t)j * n + i;
		for (c = 0; c < 3; c++) {
			x[c] = (1.0 - b) * dm[c * cells + row * n + i];
			if (b > 0.0) x[c] += b * dm[c * cells + (row + 1) * n + i];
			d[c][at] = x[c];
		}
		dpi = x[2] * vp * vp + 2.0 * rho * vp * x[0];
		d[3][at] = x[2] * vs * vs + 2.0 * rho * vs * x[1];
		AT(dc[0], j, i) = dt * dpi;
		AT(dc[1], j, i) = dt * (dpi - 2.0 * d[3][at]);
	}
	for (j = 0; j < g->nr; j++) for (i = 0; i < n; i++) {
		int ip = i + 1 < n ? i + 1 : i;
		AT(dc[3], j, i) = -AT(g->bx, j, i) * (d[2][(size_t)j * n + i] + d[2][(size_t)j * n + ip]) / (AT(g->rho, j, i) + AT(g->rho, j, ip));
	}
	for (m = 0; m < g->nh; m++) for (i = 0; i < n; i++) {
		int r[2], col[2];
		double mean = AT(g->c66, m, i) / dt, sum = 0.0;
		r[0] = m ? m - 1 : 0; r[1] = m <= g->N ? m : g->N;
		col[0] = i; col[1] = i + 1 < n ? i + 1 : i;
		AT(dc[4], m, i) = -AT(g->by, m, i) * (d[2][(size_t)r[0] * n + i] + d[2][(size_t)r[1] * n + i]) / (AT(g->rho, r[0], i) + AT(g->rho, r[1], i));
		for (a = 0; a < 2; a++) for (k = 0; k < 2; k++) {
			double mu = AT(g->rho, r[a], col[k]) * AT(g->vs, r[a], col[k]) * AT(g->vs, r[a], col[k]);
			sum += d[3][(size_t)r[a] * n + col[k]] / (mu * mu);
		}
		AT(dc[2], m, i) = dt * mean * mean / 4.0 * sum;
	}
	for (c = 0; c < 4; c++) free(d[c]);
}

static void use(double **f) { g->vx = f[0]; g->vy = f[1]; g->sxx = f[2]; g->syy = f[3]; g->sxy = f[4]; }
static void tape(double **f) {
	g->exx = f ? f[0] : NULL; g->eyy = f ? f[1] : NULL; g->gxy = f ? f[2] : NULL; g->kx = f ? f[3] : NULL; g->ky = f ? f[4] : NULL;
}
static void five(double **f) { int c; for (c = 0; c < 5; c++) f[c] = zeros((size_t)g->nh * g->stride); }

static void tangent(int shot, double *out) {
	struct psv_c1_problem p = problem(0, shot);
	struct psv_c1_shot s;
	double *base[5], *rec[5], *(*df)[5] = calloc(blocks, sizeof(*df)), *(*dc)[5] = calloc(blocks, sizeof(*dc));
	int b, n, j, i, k, c;
	psv_topo_c1_setup_model(g, p.model, p.vs_level, psv_topo_c1_min_frequency(&q, shot, nsrc), NULL, 0);
	psv_topo_c1_shot_open(&s, g, &q, shot, nsrc, ntr, NULL);
	base[0] = g->vx; base[1] = g->vy; base[2] = g->sxx; base[3] = g->syy; base[4] = g->sxy;
	five(rec);
	for (b = 1; b < blocks; b++) { five(df[b]); five(dc[b]); material_tangent(models + (size_t)b * 3 * cells, dc[b]); }
	for (n = 1; n <= NT; n++) {
		tape(rec);
		psv_topo_c1_velocity(g);
		psv_topo_c1_surface_force(g, &s, n);
		tape(NULL);
		for (b = 1; b < blocks; b++) {
			use(df[b]);
			psv_topo_c1_velocity(g);
			for (j = 0; j < g->nr; j++) for (i = 0; i < NX; i++) AT(g->vx, j, i) += AT(dc[b][3], j, i) * AT(rec[3], j, i);
			for (j = 0; j < g->nh; j++) for (i = 0; i < NX; i++) AT(g->vy, j, i) += AT(dc[b][4], j, i) * AT(rec[4], j, i);
		}
		use(base); tape(rec);
		psv_topo_c1_finish_step(g, &s, n);
		tape(NULL);
		for (b = 1; b < blocks; b++) {
			use(df[b]);
			psv_topo_c1_stress(g);
			for (j = 0; j < g->nr; j++) for (i = 0; i < NX; i++) {
				double x = AT(rec[0], j, i), y = AT(rec[1], j, i), a = AT(dc[b][0], j, i), l = AT(dc[b][1], j, i);
				AT(g->sxx, j, i) += a * x + l * y;
				AT(g->syy, j, i) += l * x + a * y;
			}
			for (j = 0; j < g->nh; j++) for (i = 0; i < NX; i++) AT(g->sxy, j, i) += AT(dc[b][2], j, i) * AT(rec[2], j, i);
			psv_topo_c1_sponge(g);
			for (k = 0; k < ntr; k++) {
				double *at = out + 2 * ((((size_t)(b - 1) * nsrc + shot - 1) * ntr + k) * NT + n - 1);
				psv_topo_c1_pick(g, &s, k, &at[0], &at[1]);
			}
		}
		use(base);
	}
	for (b = 1; b < blocks; b++) for (c = 0; c < 5; c++) { free(df[b][c]); free(dc[b][c]); }
	for (c = 0; c < 5; c++) free(rec[c]);
	free(df); free(dc);
	psv_topo_c1_shot_close(&s);
	psv_topo_c1_free(g);
}

static double dot(double **a, double **b, int (*count)(int)) {
	double sum = 0.0;
	int c, j, i;
	for (c = 0; c < 5; c++) for (j = 0; j < count(c); j++) for (i = 0; i < NX; i++) sum += AT(a[c], j, i) * AT(b[c], j, i);
	return sum;
}
static void randomize(double **f, int (*count)(int), const double *amp) {
	int c, j, i;
	for (c = 0; c < 5; c++) for (j = 0; j < count(c); j++) for (i = 0; i < NX; i++) AT(f[c], j, i) = amp[c] * uniform();
}

/* adjoint fields <-> scaled fields of the reverse run (contract, section 3) */
static void scale(double **f, int back) {
	int j, i;
	for (j = 0; j < g->nr; j++) for (i = 0; i < NX; i++) {
		double w = AT(g->bx, j, i) / g->H[j], jh = (1.0 + g->s_i[i] * g->dw_r[j]) * g->H[j];
		double a = AT(g->c11, j, i), l = AT(g->c12, j, i), x = AT(f[2], j, i), y = AT(f[3], j, i), det = a * a - l * l;
		AT(f[0], j, i) *= back ? 1.0 / w : w;
		AT(f[2], j, i) = back ? -jh * (a * x - l * y) / det : -(a * x + l * y) / jh;
		AT(f[3], j, i) = back ? -jh * (a * y - l * x) / det : -(l * x + a * y) / jh;
	}
	for (j = 0; j < g->nh; j++) for (i = 0; i < NX; i++) {
		double w = AT(g->by, j, i) / g->Hh[j], c = -AT(g->c66, j, i) / ((1.0 + g->s_h[i] * g->dw_h[j]) * g->Hh[j]);
		AT(f[1], j, i) *= back ? 1.0 / w : w;
		AT(f[4], j, i) *= back ? 1.0 / c : c;
	}
}

static void dots(void) {
	static const double vs[5] = {1, 1, 1e6, 1e6, 1e6}, one[5] = {1, 1, 1e-6, 1e-6, 1e-6}, unit[5] = {1, 1, 1, 1, 1};
	struct psv_c1_problem p = problem(0, 1);
	double *u[5], *w[5], *u0[5], *w0[5], *own[5], *sum[5], *dc[5], *G[5], *grad[3], *dm, a, b, c, d, e = 0.0, f = 0.0;
	int j, i, k;
	psv_topo_c1_setup_model(g, p.model, p.vs_level, psv_topo_c1_min_frequency(&q, 1, nsrc), NULL, 0);
	own[0] = g->vx; own[1] = g->vy; own[2] = g->sxx; own[3] = g->syy; own[4] = g->sxy;
	five(u); five(w); five(u0); five(w0); five(sum); five(dc); five(G);
	/* <w, F u> = <F^T w, u> for one step F = sponge, stress, velocity */
	randomize(u, rows, vs); randomize(w, rows, one);
	for (k = 0; k < 5; k++) { memcpy(u0[k], u[k], (size_t)g->nh * g->stride * 8); memcpy(w0[k], w[k], (size_t)g->nh * g->stride * 8); }
	use(u);
	psv_topo_c1_velocity(g); psv_topo_c1_stress(g); psv_topo_c1_sponge(g);
	a = dot(w0, u, rows);
	scale(w, 0);
	use(w);
	psv_topo_c1_sponge(g); psv_topo_c1_velocity(g); psv_topo_c1_stress(g);
	use(own);
	scale(w, 1);
	b = dot(w, u0, rows);
	/* <G, dc(dm)> = <dm, model gradient(sums)>, G from the sums as in section 3 */
	randomize(sum, crows, unit);
	{ double *order[5]; order[0] = sum[0]; order[1] = sum[1]; order[2] = sum[2]; order[3] = sum[3]; order[4] = sum[4];
	  dm = zeros(3 * cells);
	  for (k = 0; k < 3; k++) { size_t n; grad[k] = zeros(cells); for (n = 0; n < cells; n++) dm[k * cells + n] = p.model[k][n] * uniform(); }
	  material_tangent(dm, dc);
	  for (j = 0; j < g->nr; j++) for (i = 0; i < NX; i++) {
		double x = AT(g->c11, j, i), l = AT(g->c12, j, i), jh = -(1.0 + g->s_i[i] * g->dw_r[j]) * g->H[j] / (x * x - l * l);
		AT(G[0], j, i) = jh * (x * AT(sum[0], j, i) - l * AT(sum[1], j, i));
		AT(G[1], j, i) = jh * (x * AT(sum[1], j, i) - l * AT(sum[0], j, i));
		AT(G[3], j, i) = g->H[j] / AT(g->bx, j, i) * AT(sum[3], j, i);
	  }
	  for (j = 0; j < g->nh; j++) for (i = 0; i < NX; i++) {
		AT(G[2], j, i) = -(1.0 + g->s_h[i] * g->dw_h[j]) * g->Hh[j] / AT(g->c66, j, i) * AT(sum[2], j, i);
		AT(G[4], j, i) = g->Hh[j] / AT(g->by, j, i) * AT(sum[4], j, i);
	  }
	  psv_topo_c1_model_gradient(g, order, grad); }
	c = dot(G, dc, crows);
	for (d = 0.0, k = 0; k < 3; k++) { size_t n; for (n = 0; n < cells; n++) d += grad[k][n] * dm[k * cells + n]; }
	/* <r, sampling of u> = <injection of r, u>; the injection adds b / W times the transpose */
	{ struct psv_c1_shot s;
	  double *r = zeros((size_t)2 * ntr * NT), *z[5];
	  psv_topo_c1_shot_open(&s, g, &q, 1, nsrc, ntr, NULL);
	  five(z);
	  use(u0);
	  for (k = 0; k < ntr; k++) {
		double *at = r + (size_t)2 * k * NT, x, y;
		at[0] = uniform(); at[1] = uniform();
		psv_topo_c1_pick(g, &s, k, &x, &y);
		e += at[0] * x + at[1] * y;
	  }
	  use(z);
	  psv_topo_c1_inject(g, &s, r, 1);
	  use(own);
	  for (j = 0; j < g->nr; j++) for (i = 0; i < NX; i++) f += AT(z[0], j, i) * g->H[j] / AT(g->bx, j, i) * AT(u0[0], j, i);
	  for (j = 0; j < g->nh; j++) for (i = 0; i < NX; i++) f += AT(z[1], j, i) * g->Hh[j] / AT(g->by, j, i) * AT(u0[1], j, i);
	  psv_topo_c1_shot_close(&s); }
	printf("{\"step\": [%.17g, %.17g], \"material\": [%.17g, %.17g], \"sampling\": [%.17g, %.17g]}\n", a, b, c, d, e, f);
	psv_topo_c1_free(g);
}

int main(int argc, char **argv) {
	size_t bytes, trace, at;
	float *obs;
	double *value, *traces;
	FILE *selection;
	int s, k, n, b, c;
	MPI_Init(&argc, &argv);
	FP = stderr;
	setvbuf(stdout, NULL, _IONBF, 0);   /* MPI_Abort drops buffered messages */
	if (argc != 12) { fprintf(stderr, "usage\n"); MPI_Abort(MPI_COMM_WORLD, 2); }
	NX = atoi(argv[2]); NY = atoi(argv[3]); DH = atof(argv[4]); DT = atof(argv[5]); NT = atoi(argv[6]); NDT = 1;
	PSV_TOPO_STRIP = atof(argv[7]); PSV_TOPO_SPONGE_W = atof(argv[8]); PSV_TOPO_SPONGE_RATE = atof(argv[9]);
	nsrc = atoi(argv[10]); ntr = atoi(argv[11]);
	RUN_MULTIPLE_SHOTS = 1; READREC = 1; QUELLART = 1; N_ORDER = 0; QUELLTYPB = 1;
	strcpy(REC_FILE, "receiver"); strcpy(PSV_TOPO_FILE, "topo/profile.txt");
	cells = (size_t)NX * NY;
	models = load("models.f64", &bytes);
	blocks = (int)(bytes / (3 * cells * sizeof(double)));
	shots = load("sources.f64", &bytes);
	obs = load("observed.f32", &bytes);
	q.srcpos = matrix(1, 8, 1, nsrc); q.signals = matrix(1, 1, 1, NT);
	for (s = 1; s <= nsrc; s++) {
		set_shot(s);
		signals[s] = q.signals;
		ox[s] = matrix(1, ntr, 1, NT); oy[s] = matrix(1, ntr, 1, NT);
		for (k = 0; k < ntr; k++) for (n = 0; n < NT; n++) {
			ox[s][k + 1][n + 1] = obs[(((size_t)(s - 1) * 2) * ntr + k) * NT + n];
			oy[s][k + 1][n + 1] = obs[(((size_t)(s - 1) * 2 + 1) * ntr + k) * NT + n];
		}
	}
	selection = fopen("select.txt", "r");
	if (selection) select_data(selection);
	trace = (size_t)2 * ntr * NT;
	if (strcmp(argv[1], "objective") == 0 || strcmp(argv[1], "gradient") == 0) {
		int gradient = argv[1][0] == 'g';
		double *grad[3], *all = zeros(3 * cells), *one = zeros(3 * cells);
		if (gradient) blocks = 1;
		value = zeros(blocks); traces = zeros(trace * nsrc * blocks);
		for (c = 0; c < 3; c++) grad[c] = one + c * cells;
		for (b = 0; b < blocks; b++) for (s = 1; s <= nsrc; s++) {
			struct psv_c1_problem p = problem(b, s);
			psv_topo_c1_traces = traces + trace * ((size_t)b * nsrc + s - 1);
			value[b] += gradient ? psv_topo_c1_gradient(&p, grad, NULL) : psv_topo_c1_objective(&p);
			for (at = 0; gradient && at < 3 * cells; at++) { all[at] += one[at]; one[at] = 0.0; }   /* as in the program */
		}
		save("objective.f64", value, blocks);
		save("traces.f64", traces, trace * nsrc * blocks);
		if (gradient) save("gradient.f64", all, 3 * cells);
		printf("{\"objective\": %.17g}\n", value[0]);
	} else if (strcmp(argv[1], "tangent") == 0) {
		traces = zeros(trace * nsrc * (blocks - 1));
		for (s = 1; s <= nsrc; s++) tangent(s, traces);
		save("traces.f64", traces, trace * nsrc * (blocks - 1));
		printf("{\"directions\": %d}\n", blocks - 1);
	} else if (strcmp(argv[1], "dots") == 0) dots();
	else err("task");
	MPI_Finalize();
	return 0;
}
