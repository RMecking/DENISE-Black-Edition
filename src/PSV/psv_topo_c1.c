/*------------------------------------------------------------------------
 *  P6-C1-VORWAERTS-01: one shot on the terrain-following SBP grid, called by
 *  FD_PSV() instead of psv() when PSV_TOPO_C1 = 1
 *  (docs/p6_c1_vorwaerts_01_contract.md); forces on the surface:
 *  docs/p6_c1_oberflaeche_02_contract.md.
 *  ----------------------------------------------------------------------*/

#include "fd.h"
#include "psv_topo_c1.h"

#define TEXT 512
#define ENERGY_SAMPLES 400
#define ON_SURFACE 1.0e-3       /* a receiver or force this close to the surface (in DH) lies on it */

double *psv_topo_c1_traces = NULL;

/* bilinear weights in grid coordinates; h_rows: rows 0, DH/2, 3DH/2, ..;
 * offset: position of column 0 */
static struct psv_c1_point locate(const struct psv_topo_c1 *g, double x, double eta, int h_rows, double offset) {
	struct psv_c1_point p;
	double fi = (x - offset) / g->dh, fj = eta / g->dh, a, b;
	int i0, j0, rows = h_rows ? g->nh : g->nr;
	if (h_rows) fj = fj < 0.5 ? 2.0 * fj : (fj > g->N - 0.5 ? g->N + 2.0 * (fj - g->N + 0.5) : fj + 0.5);
	if (fabs(fi - floor(fi + 0.5)) < 1.0e-9) fi = floor(fi + 0.5);
	if (fabs(fj - floor(fj + 0.5)) < 1.0e-9) fj = floor(fj + 0.5);
	i0 = min((int)floor(fi), g->nx - 2);
	j0 = min((int)floor(fj), rows - 2);
	if (i0 < 0 || j0 < 0) err(" P6-C1: a source or receiver lies outside the grid. ");
	a = fi - i0;
	b = fj - j0;
	p.j[0] = j0;     p.i[0] = i0;     p.w[0] = (1.0 - a) * (1.0 - b);
	p.j[1] = j0;     p.i[1] = i0 + 1; p.w[1] = a * (1.0 - b);
	p.j[2] = j0 + 1; p.i[2] = i0;     p.w[2] = (1.0 - a) * b;
	p.j[3] = j0 + 1; p.i[3] = i0 + 1; p.w[3] = a * b;
	return p;
}

/* x, y in the coordinates of the input files; least: smallest normal depth,
 * 0 for receivers and forces; returns eta */
static double place(const struct psv_topo_c1 *g, const char *what, int k, double x, double y, double least, double *depth) {
	char text[TEXT];
	double xe = (g->nx - 1) * g->dh, xr = x - g->dh, yr = y - g->dh;
	if (!isfinite(x) || !isfinite(y) || xr < g->sponge_w || xr > xe - g->sponge_w || yr > g->N * g->dh - g->sponge_w) {
		snprintf(text, TEXT, " P6-C1: %s %d at x = %.6g m, y = %.6g m lies in the sponge or outside the model. ", what, k, x, y);
		err(text);
	}
	if (least == 0.0 && fabs(yr - psv_topo_c1_surface(g, xr, NULL)) <= ON_SURFACE * g->dh) return *depth = 0.0;
	*depth = psv_topo_c1_normal_depth(g, xr, yr);
	if (*depth < least * (1.0 - 1.0e-6)) {
		snprintf(text, TEXT, " P6-C1: %s %d at x = %.6g m, y = %.6g m has normal depth %.6g m below the surface (surface at y = %.6g m); at least %.6g m is required (explosions: DH, forces and receivers: 0). ",
		         what, k, x, y, *depth, g->dh + psv_topo_c1_surface(g, xr, NULL), least);
		err(text);
	}
	return psv_topo_c1_eta(g, xr, yr);
}

/* receiver positions once more, in double precision and not rounded */
double *psv_topo_c1_receivers(int ishot, int ntr) {
	extern char REC_FILE[STRING_SIZE];
	extern int READREC;
	extern float REFREC[4];
	char name[STRING_SIZE + 32], text[TEXT];
	double *xy = (double *)malloc((size_t)(2 * ntr + 1) * sizeof(double)), x, y;
	int k = 0, found = 0, n;
	FILE *fp;
	if (READREC == 1) snprintf(name, sizeof(name), "%s.dat", REC_FILE);
	else snprintf(name, sizeof(name), "%s_shot_%i.dat", REC_FILE, ishot);
	fp = fopen(name, "r");
	if (!fp || !xy) err(" P6-C1: the receiver file could not be opened. ");
	while ((n = fscanf(fp, "%lf%lf", &x, &y)) == 2) {
		if (k < ntr) {
			xy[2 * k] = x + (double)REFREC[1];
			xy[2 * k + 1] = psv_topo_c1_file_y(xy[2 * k], y) + (double)REFREC[2];
			k++;
		}
		found++;
	}
	fclose(fp);
	/* receiver() stops at the same place and would drop the receivers behind it */
	if (n != EOF) {
		snprintf(text, TEXT, " P6-C1: the receiver file could not be read to its end; after %d receivers there is something other than x and y (comments are not supported). ", found);
		err(text);
	}
	if (found != ntr) err(" P6-C1: the number of receivers differs from the receiver file (two receivers on the same grid node are not supported, every line needs x and y, and the last line needs a line end). ");
	return xy;
}

/* time function of one source: explosion, the DENISE rate (s[n+1] - s[n-1])/DT of
 * psource.c; force, (s[n] + s[n-1])/2 in the middle of the velocity step n.  An
 * inversion stage with TIME_FILT filters the signal, which is then used as it is */
static void source_rate(double *rate, const float *spos, const float *signal, int force) {
	extern int NT, QUELLART, N_ORDER, MODE, TIME_FILT;
	extern float DT;
	double dt = (double)DT, fc = (double)spos[5], ts = 1.0 / fc, tau;
	double *s = (double *)calloc((size_t)NT + 2, sizeof(double));
	int n;
	if (!s) err(" PSV_TOPO_C1: allocation of the source signal failed. ");
	for (n = 1; n <= NT; n++) {
		if (QUELLART == 1 && N_ORDER == 0 && !(MODE == 1 && TIME_FILT)) {
			tau = PI * (n * dt - 1.5 * ts - (double)spos[4]) / (1.5 * ts);
			s[n] = (double)spos[6] * (1.0 - 4.0 * tau * tau) * exp(-2.0 * tau * tau);
		} else s[n] = (double)signal[n];
	}
	for (n = 1; n <= NT; n++) rate[n] = force ? 0.5 * (s[n] + s[n - 1]) : (s[n + 1] - s[n - 1]) / dt;
	free(s);
}

static void add_source(struct psv_topo_c1 *g, const struct psv_c1_point *p, double amp) {
	int k;
	for (k = 0; k < 4; k++) {
		int j = p->j[k], i = p->i[k];
		double v;
		if (p->w[k] == 0.0) continue;
		v = amp * p->w[k] / (g->H[j] * (1.0 + g->s_i[i] * g->dw_r[j]));
		psv_c1_row(g, g->sxx, j)[i] += v;
		psv_c1_row(g, g->syy, j)[i] += v;
	}
}

/* v += b f with the load f = w F / (W DH^2) of the surface nodes; f joins the
 * recorded force k, from which the reverse run forms the density gradient */
static void add_load(struct psv_topo_c1 *g, const struct psv_c1_point *p, double amp,
                     double *v, double *b, double *k, const double *W) {
	int q;
	if (amp == 0.0) return;
	for (q = 0; q < 4; q++) {
		int j = p->j[q], i = p->i[q];
		double f;
		if (p->w[q] == 0.0) continue;
		f = p->w[q] * amp / (W[j] * g->dh * g->dh);
		psv_c1_row(g, v, j)[i] += psv_c1_row(g, b, j)[i] * f;
		if (k) psv_c1_row(g, k, j)[i] += f;
	}
}

/* forces on the surface, time step n = 1..NT, after the velocity update */
void psv_topo_c1_surface_force(struct psv_topo_c1 *g, const struct psv_c1_shot *s, int n) {
	int k;
	for (k = 0; k < s->ns; k++) {
		const struct psv_c1_force *f = &s->force[k];
		if (!f->active) continue;
		add_load(g, &f->at_vx, f->x * s->rate[k + 1][n], g->vx, g->bx, g->kx, g->H);
		add_load(g, &f->at_vy, f->y * s->rate[k + 1][n], g->vy, g->by, g->ky, g->Hh);
	}
}

static double pick(struct psv_topo_c1 *g, double *f, const struct psv_c1_point *p) {
	double v = 0.0;
	int k;
	for (k = 0; k < 4; k++) v += p->w[k] * psv_c1_row(g, f, p->j[k])[p->i[k]];
	return v;
}

/* lowest source frequency of the shot; checks the source type */
double psv_topo_c1_min_frequency(const struct acq *acq, int ishot, int nsrc) {
	extern int RUN_MULTIPLE_SHOTS;
	double fc_min = INFINITY;
	int k, ns = RUN_MULTIPLE_SHOTS ? 1 : nsrc;
	for (k = 1; k <= ns; k++) {
		int l = RUN_MULTIPLE_SHOTS ? ishot : k;
		float type = acq->srcpos[8][l];
		if (type != 1.0f && type != 2.0f && type != 3.0f && type != 4.0f) err(" P6-C1: PSV_TOPO_C1=1 supports the source types 1 (explosion in the ground) and 2, 3, 4 (force on the surface). ");
		if (!(acq->srcpos[5][l] > 0.0f)) err(" P6-C1: the source frequency must be > 0. ");
		fc_min = fmin(fc_min, (double)acq->srcpos[5][l]);
	}
	return fc_min;
}

/* opens the report file and writes its grid block */
FILE *psv_topo_c1_report(const struct psv_topo_c1 *g, const char *name) {
	extern int NT, NDT, PSV_TOPO_DEPTH;
	char text[STRING_SIZE + TEXT];
	FILE *out = fopen(name, "w");
	if (!out) { snprintf(text, sizeof(text), " P6-C1: the report file could not be written: %s ", name); err(text); }
	fprintf(out, "# P6-C1-VORWAERTS-01 report; positions in the coordinates of the input files (node i at i*DH)\n");
	if (PSV_TOPO_DEPTH) fprintf(out, "# PSV_TOPO_DEPTH 1: y of sources and receivers is DH + s(x) + depth of the input files\n");
	fprintf(out, "grid nx %d ny %d dh %.17g dt %.17g nt %d ndt %d\n", g->nx, g->nr, g->dh, g->dt, NT, NDT);
	fprintf(out, "time sample n of the solver belongs to t = n*DT\n");
	fprintf(out, "surface_range h_max %.17g relief %.17g slope_max %.17g radius_min %.17g\n", g->h_max, g->s_max, g->slope_max, g->radius_min);
	fprintf(out, "strip eta_d %.17g j_min %.17g\n", g->eta_d, g->j_min);
	fprintf(out, "step omega %.17g vp_max %.17g dt_max %.17g\n", g->omega, g->vp_max, g->dt_max);
	fprintf(out, "sponge width %.17g rate %.17g\n", g->sponge_w, g->sponge_rate);
	return out;
}

/* places source k = 0.. with the entries spos of the source file */
static void open_source(struct psv_c1_shot *s, const struct psv_topo_c1 *g, int k, int l,
                        const float *spos, const float *signal, FILE *out) {
	struct psv_c1_force *f = &s->force[k];
	int type = (int)spos[8];
	double x = (double)spos[1], y = (double)spos[2], eta, depth, azimuth = (double)spos[7] * PI / 180.0;
	f->active = type != 1;
	eta = place(g, "source", l, x, y, f->active ? 0.0 : g->dh, &depth);
	source_rate(s->rate[k + 1], spos, signal, f->active);
	if (out) fprintf(out, "source %d %.17g %.17g %.17g %.17g\n", l, x, y, eta, depth);
	if (!f->active) {
		s->src[k] = locate(g, x - g->dh, eta, 0, 0.0);
		return;
	}
	if (depth != 0.0) {
		char text[TEXT];
		snprintf(text, TEXT, " P6-C1: source %d at x = %.6g m, y = %.6g m is a force %.6g m below the surface (surface at y = %.6g m); a force must lie on the surface. ",
		         l, x, y, depth, g->dh + psv_topo_c1_surface(g, x - g->dh, NULL));
		err(text);
	}
	/* directions of update_v_PML_PSV.c */
	f->x = type == 2 ? 1.0 : (type == 4 ? -sin(azimuth) : 0.0);
	f->y = type == 3 ? 1.0 : (type == 4 ? cos(azimuth) : 0.0);
	f->at_vx = locate(g, x - g->dh, 0.0, 0, 0.5 * g->dh);
	f->at_vy = locate(g, x - g->dh, 0.0, 1, 0.0);
	if (out) fprintf(out, "# force k type fx fy\nforce %d %d %.17g %.17g\n", l, type, f->x, f->y);
}

/* places sources and receivers of one shot; out: open report or NULL */
void psv_topo_c1_shot_open(struct psv_c1_shot *s, const struct psv_topo_c1 *g, const struct acq *acq,
                           int ishot, int nsrc, int ntr, FILE *out) {
	extern int NT, RUN_MULTIPLE_SHOTS;
	double *xy, eta, depth;
	int k, n;
	s->ishot = ishot;
	s->ns = RUN_MULTIPLE_SHOTS ? 1 : nsrc;
	s->ntr = ntr;
	s->src = (struct psv_c1_point *)malloc((size_t)s->ns * sizeof(*s->src));
	s->force = (struct psv_c1_force *)calloc((size_t)s->ns, sizeof(*s->force));
	s->rx = (struct psv_c1_point *)malloc((size_t)(ntr + 1) * sizeof(*s->rx));
	s->ry = (struct psv_c1_point *)malloc((size_t)(ntr + 1) * sizeof(*s->ry));
	s->rate = dmatrix(1, s->ns, 1, NT);
	if (!s->src || !s->force || !s->rx || !s->ry) err(" PSV_TOPO_C1: allocation of the acquisition failed. ");
	if (out) fprintf(out, "# source k x y eta normal_depth\n");
	for (k = 1; k <= s->ns; k++) {
		float spos[9];
		int l = RUN_MULTIPLE_SHOTS ? ishot : k;
		for (n = 1; n <= 8; n++) spos[n] = acq->srcpos[n][l];
		open_source(s, g, k - 1, l, spos, acq->signals[k], out);
	}
	xy = psv_topo_c1_receivers(ishot, ntr);
	if (out) fprintf(out, "# receiver k x y eta normal_depth\n");
	for (k = 0; k < ntr; k++) {
		eta = place(g, "receiver", k + 1, xy[2 * k], xy[2 * k + 1], 0.0, &depth);
		s->rx[k] = locate(g, xy[2 * k] - g->dh, eta, 0, 0.5 * g->dh);
		s->ry[k] = locate(g, xy[2 * k] - g->dh, eta, 1, 0.0);
		if (out) fprintf(out, "receiver %d %.17g %.17g %.17g %.17g\n", k + 1, xy[2 * k], xy[2 * k + 1], eta, depth);
	}
	free(xy);
	if (!out) return;
	fprintf(out, "# surface i x y slope (y = DH + s)\n");
	for (k = 0; k < g->nx; k++)
		fprintf(out, "surface %d %.17g %.17g %.17g\n", k + 1, (k + 1) * g->dh, g->dh + g->s_i[k], g->ds_i[k]);
}

void psv_topo_c1_shot_close(struct psv_c1_shot *s) {
	extern int NT;
	free(s->src); free(s->force); free(s->rx); free(s->ry);
	free_dmatrix(s->rate, 1, s->ns, 1, NT);
}

/* the part of time step n = 1..NT after the velocity update and the forces */
void psv_topo_c1_finish_step(struct psv_topo_c1 *g, const struct psv_c1_shot *s, int n) {
	int k;
	psv_topo_c1_stress(g);
	for (k = 0; k < s->ns; k++) if (!s->force[k].active) add_source(g, &s->src[k], s->rate[k + 1][n]);
	psv_topo_c1_sponge(g);
}

/* unrounded sample of receiver k = 0..ntr-1 */
void psv_topo_c1_pick(struct psv_topo_c1 *g, const struct psv_c1_shot *s, int k, double *u, double *v) {
	*u = pick(g, g->vx, &s->rx[k]);
	*v = pick(g, g->vy, &s->ry[k]);
}

void psv_topo_c1(struct matPSV *matPSV, struct seisPSV *seisPSV, struct acq *acq, int ishot, int nsrc, int ntr) {
	extern int NT;
	extern char SEIS_FILE_VX[STRING_SIZE];
	extern FILE *FP;
	struct psv_topo_c1 grid, *g = &grid;
	struct psv_c1_shot shot;
	double *vx_old = NULL, *vy_old = NULL, es = 0.0;
	double t0 = MPI_Wtime();
	size_t bytes;
	int k, n, every = max(1, NT / ENERGY_SAMPLES);
	char name[STRING_SIZE + 32];
	FILE *out;

	psv_topo_c1_setup(g, matPSV->ppi, matPSV->pu, matPSV->prho, psv_topo_c1_min_frequency(acq, ishot, nsrc), FP);
	snprintf(name, sizeof(name), "%s.topo_c1.shot%d", SEIS_FILE_VX, ishot);
	out = psv_topo_c1_report(g, name);
	psv_topo_c1_shot_open(&shot, g, acq, ishot, nsrc, ntr, out);
	fprintf(out, "# energy n (per DH^2, before the source of step n+1)\n");

	bytes = (size_t)g->nh * g->stride * sizeof(double);
	vx_old = (double *)malloc(bytes);
	vy_old = (double *)malloc(bytes);
	if (!vx_old || !vy_old) err(" PSV_TOPO_C1: allocation of the energy fields failed. ");
	for (n = 1; n <= NT; n++) {
		int energy = (n > 1 && (n - 1) % every == 0);
		if (energy) {
			es = psv_topo_c1_stress_energy(g);
			memcpy(vx_old, g->vx, bytes);
			memcpy(vy_old, g->vy, bytes);
		}
		psv_topo_c1_velocity(g);
		if (energy) {
			es += psv_topo_c1_kinetic(g, vx_old, vy_old);
			fprintf(out, "energy %d %.17g\n", n - 1, es);
			if (!isfinite(es)) { fclose(out); err(" P6-C1: the wavefield is not finite; simulation is unstable. "); }
		}
		psv_topo_c1_surface_force(g, &shot, n);
		psv_topo_c1_finish_step(g, &shot, n);
		for (k = 0; k < ntr; k++) {
			double u, v;
			psv_topo_c1_pick(g, &shot, k, &u, &v);
			(*seisPSV).sectionvx[k + 1][n] = (float)u;
			(*seisPSV).sectionvy[k + 1][n] = (float)v;
			if (psv_topo_c1_traces) {
				size_t at = 2 * ((size_t)k * NT + n - 1);
				psv_topo_c1_traces[at] = u;
				psv_topo_c1_traces[at + 1] = v;
			}
		}
	}
	fclose(out);
	fprintf(FP, " P6-C1: shot %d, %d steps in %.1f s; report in %s\n", ishot, NT, MPI_Wtime() - t0, name);
	fflush(FP);
	free(vx_old); free(vy_old);
	psv_topo_c1_shot_close(&shot);
	psv_topo_c1_free(g);
}
