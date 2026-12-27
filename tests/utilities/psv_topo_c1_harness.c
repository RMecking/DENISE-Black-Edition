/* P6-C1-VORWAERTS-01 harness.
 *
 * usage: psv_topo_c1_harness step NX NY SEED
 *          flat surface: one step on random float fields and a random
 *          material against the FD4 kernels update_v_PML_PSV and
 *          update_s_elastic_PML_PSV, points at least 12 nodes from the edges
 *        psv_topo_c1_harness energy NX NY DH FRACTION STEPS SEED PROFILE STRIP
 *          random material and fields, no sponge: drift of the discrete
 *          energy at FRACTION of the admissible DT; norm bound
 *        psv_topo_c1_harness norm ...   the same arguments, uniform material
 *        psv_topo_c1_harness shot NX NY DH DT NT STRIP WIDTH RATE X Y FC NTR [TYPE ANGLE]
 *          the shot driver on the model and receiver files of a deck (current
 *          directory), explosion if TYPE is missing; writes the unrounded traces
 *          to traces.f64
 * prints one JSON object. */

#include "fd.h"
#include "globvar.h"
#include "psv_topo_c1.h"

void visco_psv_exact_velocity(int j, int i, float force_x, float force_y) { (void)j; (void)i; (void)force_x; (void)force_y; }
FILE *FP;
int MYID = 0;

static unsigned long long state = 88172645463325252ULL;
static double uniform(void) {
	state ^= state << 13; state ^= state >> 7; state ^= state << 17;
	return (double)(state >> 11) / 9007199254740992.0 * 2.0 - 1.0;
}
static float **field(double base, double spread) {
	float **f = matrix(-3, NY + 4, -3, NX + 4);
	int i, j;
	for (j = -3; j <= NY + 4; j++) for (i = -3; i <= NX + 4; i++) f[j][i] = (float)(base + spread * uniform());
	return f;
}
static void import(struct psv_topo_c1 *g, double *dst, float **src, int rows, int shift) {
	int i, j;
	for (j = 0; j < rows; j++) for (i = 0; i < NX; i++) psv_c1_row(g, dst, j)[i] = src[j + shift][i + 1];
}
static double compare(struct psv_topo_c1 *g, double *a, float **b, int shift) {
	double d = 0.0, m = 0.0;
	int i, j;
	for (j = 12; j < NY - 12; j++) for (i = 12; i < NX - 12; i++) {
		double u = psv_c1_row(g, a, j)[i], v = b[j + shift][i + 1];
		d = fmax(d, fabs(u - v)); m = fmax(m, fabs(v));
	}
	return d / m;
}

static float **load_model(const char *name) {
	float **f = matrix(-3, NY + 4, -3, NX + 4);
	FILE *fp = fopen(name, "rb");
	int i, j;
	for (i = 1; i <= NX; i++) for (j = 1; j <= NY; j++)
		if (!fp || fread(&f[j][i], sizeof(float), 1, fp) != 1) err("model file");
	fclose(fp);
	return f;
}

static int shot(int argc, char **a) {
	struct matPSV m;
	struct seisPSV s;
	struct acq q;
	int ntr = atoi(a[13]), k;
	FILE *fp;
	NX = atoi(a[2]); NY = atoi(a[3]); DH = atof(a[4]); DT = atof(a[5]); NT = atoi(a[6]); NDT = 1;
	PSV_TOPO_STRIP = atof(a[7]); PSV_TOPO_SPONGE_W = atof(a[8]); PSV_TOPO_SPONGE_RATE = atof(a[9]);
	RUN_MULTIPLE_SHOTS = 1; READREC = 1; QUELLART = 1; N_ORDER = 0;
	strcpy(REC_FILE, "receiver"); strcpy(SEIS_FILE_VX, "harness"); strcpy(PSV_TOPO_FILE, "topo/profile.txt");
	m.ppi = load_model("model/m.vp"); m.pu = load_model("model/m.vs"); m.prho = load_model("model/m.rho");
	s.sectionvx = matrix(1, ntr, 1, NT); s.sectionvy = matrix(1, ntr, 1, NT);
	q.srcpos = matrix(1, 8, 1, 1); q.signals = matrix(1, 1, 1, NT);
	q.srcpos[1][1] = atof(a[10]); q.srcpos[2][1] = atof(a[11]); q.srcpos[3][1] = q.srcpos[4][1] = 0.0f;
	q.srcpos[5][1] = atof(a[12]); q.srcpos[6][1] = 1.0f; q.srcpos[7][1] = argc > 14 ? atof(a[15]) : 0.0f; q.srcpos[8][1] = argc > 14 ? atof(a[14]) : 1.0f;
	psv_topo_c1_traces = calloc((size_t)2 * ntr * NT, sizeof(double));
	psv_topo_c1(&m, &s, &q, 1, 1, ntr);
	fp = fopen("traces.f64", "wb");
	k = fwrite(psv_topo_c1_traces, sizeof(double), (size_t)2 * ntr * NT, fp) == (size_t)2 * ntr * NT;
	fclose(fp);
	printf("{\"written\": %d}\n", k);
	MPI_Finalize();
	return k ? 0 : 1;
}

int main(int argc, char **argv) {
	struct psv_topo_c1 grid, *g = &grid;
	float **vp, **vs, **rho;
	int step, k;
	MPI_Init(&argc, &argv);
	FP = stderr;
	if ((argc == 14 || argc == 16) && strcmp(argv[1], "shot") == 0) return shot(argc, argv);
	step = argc == 5 && strcmp(argv[1], "step") == 0;
	if (!step && !(argc == 10 && (strcmp(argv[1], "energy") == 0 || strcmp(argv[1], "norm") == 0))) { fprintf(stderr, "usage\n"); MPI_Abort(MPI_COMM_WORLD, 2); }
	NX = atoi(argv[2]); NY = atoi(argv[3]);
	NPROCX = NPROCY = 1; FDORDER = 4; INVMAT1 = 1; MAXRELERROR = 0; FW = 0; BOUNDARY = 0; FREE_SURF = 0; GRAD_FORM = 0;
	POS[1] = POS[2] = 0;
	state ^= 0x9E3779B97F4A7C15ULL * (unsigned long long)(step ? atoi(argv[4]) : atoi(argv[7]));
	for (k = 0; k < 20; k++) uniform();
	{ double z = strcmp(argv[1], "norm") ? 1.0 : 0.0;    /* norm: uniform material */
	  vp = field(1500.0, 300.0 * z); vs = field(700.0, 200.0 * z); rho = field(1900.0, 200.0 * z); }
	PSV_TOPO_SPONGE_W = 1.0e-3f; PSV_TOPO_SPONGE_RATE = 1.0f;
	if (step) {
		float **vx = field(0, 1), **vy = field(0, 1), **sxx = field(0, 1e6), **syy = field(0, 1e6), **sxy = field(0, 1e6);
		float **rip = field(0, 0), **rjp = field(0, 0), **mu = field(0, 0), **w = field(0, 0);
		float *hc, *z = vector(-10, NX + NY + 10);
		FILE *fp = fopen("flat.txt", "w");
		DH = 0.5f; DT = 1.0e-4f;
		fprintf(fp, "0 5\n%g 5\n%g 5\n", 0.5 * NX, 2.0 * NX);
		fclose(fp);
		strcpy(PSV_TOPO_FILE, "flat.txt");
		PSV_TOPO_STRIP = 10.0f;
		psv_topo_c1_setup(g, vp, vs, rho, 1.0e9, FP);
		import(g, g->vx, vx, g->nr, 1); import(g, g->sxx, sxx, g->nr, 1); import(g, g->syy, syy, g->nr, 1);
		import(g, g->vy, vy, g->nh, 0); import(g, g->sxy, sxy, g->nh, 0);
		av_mue(vs, mu, rho); av_rho(rho, rip, rjp);
		hc = holbergcoeff();
		update_v_PML_PSV(1, NX, 1, NY, 1, vx, w, w, vy, w, w, w, w, sxx, syy, sxy, rip, rjp, NULL, NULL, NULL, 0, NULL, hc, 0, 0,
		                 z, z, z, z, z, z, z, z, z, z, z, z, w, w, w, w, 0);
		psv_topo_c1_velocity(g);
		printf("{\"vx\": %.3e, \"vy\": %.3e, ", compare(g, g->vx, vx, 1), compare(g, g->vy, vy, 0));
		/* the same velocities for the stress step */
		import(g, g->vx, vx, g->nr, 1); import(g, g->vy, vy, g->nh, 0);
		update_s_elastic_PML_PSV(1, NX, 1, NY, NX, NY, vx, vy, w, w, w, w, sxx, syy, sxy, vp, vs, mu, NULL, rho, hc, 0,
		                 z, z, z, z, z, z, z, z, z, z, z, z, w, w, w, w, 0);
		psv_topo_c1_stress(g);
		printf("\"sxx\": %.3e, \"syy\": %.3e, \"sxy\": %.3e}\n", compare(g, g->sxx, sxx, 1), compare(g, g->syy, syy, 1), compare(g, g->sxy, sxy, 0));
	} else {
		double fraction = atof(argv[5]), e, e0 = 0.0, drift = 0.0, start, change = 0.0, *ox, *oy, *f[5], amp[5] = {1, 1, 1e6, 1e6, 1e6};
		int nt = atoi(argv[6]), n, i, j, rows[5];
		size_t bytes;
		DH = atof(argv[4]); DT = 1.0e-9f;
		strcpy(PSV_TOPO_FILE, argv[8]);
		PSV_TOPO_STRIP = atof(argv[9]);
		psv_topo_c1_setup(g, vp, vs, rho, 1.0e9, FP);
		{ double dt = fraction * g->dt_max; psv_topo_c1_scale_dt(g, dt / g->dt); g->dt = dt; }
		bytes = (size_t)g->nh * g->stride * sizeof(double);
		ox = malloc(bytes); oy = malloc(bytes);
		f[0] = g->vx; f[1] = g->vy; f[2] = g->sxx; f[3] = g->syy; f[4] = g->sxy;
		rows[0] = rows[2] = rows[3] = g->nr; rows[1] = rows[4] = g->nh;
		for (k = 0; k < 5; k++) for (j = 0; j < rows[k]; j++) for (i = 0; i < NX; i++) psv_c1_row(g, f[k], j)[i] = amp[k] * uniform();
		start = psv_c1_row(g, g->vx, NY / 2)[NX / 2];
		for (n = 0; n < nt; n++) {
			e = psv_topo_c1_stress_energy(g);
			memcpy(ox, g->vx, bytes); memcpy(oy, g->vy, bytes);
			psv_topo_c1_velocity(g);
			e += psv_topo_c1_kinetic(g, ox, oy);
			psv_topo_c1_stress(g);
			change = fmax(change, fabs(psv_c1_row(g, g->vx, NY / 2)[NX / 2] - start));
			if (n == 0) e0 = e;
			if (!isfinite(e)) { drift = INFINITY; break; }
			drift = fmax(drift, fabs(e / e0 - 1.0));
		}
		printf("{\"omega\": %.17g, \"dt_max\": %.17g, \"j_min\": %.17g, \"e0\": %.17g, \"drift\": %.17g, \"change\": %.3g, \"last\": %.17g, \"steps\": %d}\n",
		       g->omega, g->dt_max, g->j_min, e0, isfinite(drift) ? drift : 1e300, change, e, n);
	}
	psv_topo_c1_free(g);
	MPI_Finalize();
	return 0;
}
