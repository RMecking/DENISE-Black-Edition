/*------------------------------------------------------------------------
 *  P6-C1-GRADIENT-01: the curvilinear P/SV run (PSV_TOPO_C1 = 1) in the
 *  optimization loop of the exact P/SV path, MODE = 1
 *  (docs/p6_c1_gradient_01_contract.md, section 5); choice of the data:
 *  docs/p6_c1_datenweg_01_contract.md.
 *  ----------------------------------------------------------------------*/

#include "fd.h"
#include "psv_topo_c1.h"

static unsigned char *fixed_cell = NULL;   /* 1: above the surface or in the sponge */
static double vs_level = 0.0;              /* largest Vs of the start model */
static double fc_filter = INFINITY;        /* lowest FC_END of all filtered stages */
static double fc_level = 0.0;              /* the lower of it and of all source frequencies */

int psv_topo_c1_fwi_active(void) {
	extern int PSV_TOPO_C1, MODE;
	return PSV_TOPO_C1 == 1 && MODE == 1;
}

/* workflow parameters of one stage, called for all of them before stage 1;
 * deck parameters: psv_topo_c1_check_config */
void psv_topo_c1_fwi_check_stage(int stage, struct acq *acq, int nsrc, int ntr) {
	extern int TIME_FILT, INV_STF, NORMALIZE, N_ORDER, LNORM, ROWI;
	extern int EPRECOND, SPATFILTER, INV_RHO_ITER, INV_QS_ITER, ITERMAX, OPT_STEP_SCALING;
	extern float FC_END, WD_DAMP, WD_DAMP1;
	const char *violated = NULL;
	if (INV_STF != 0)
		err(" P6-C1 gradient: source estimation is not available: INV_STF=0 is required in every stage. ");
	if (NORMALIZE != 0 || N_ORDER != 0)
		err(" P6-C1 gradient: the data are used as they are: NORMALIZE=0 and N_ORDER=0 are required in every stage. ");
	if (LNORM != 2 || ROWI != 0)
		err(" P6-C1 gradient: the objective is the sum of squared residuals: LNORM=2 and ROWI=0 are required in every stage. ");
	if (EPRECOND != 0)
		err(" P6-C1 gradient: EPRECOND=0 is required in every stage. ");
	/* P6-C1-GLAETTUNG-01, section 2 */
	if (SPATFILTER != 0 && SPATFILTER != 3 && SPATFILTER != 4)
		violated = "SPATFILTER must be 0, 3 or 4";
	else if (SPATFILTER != 0 && (!isfinite(WD_DAMP) || !(WD_DAMP > 0.0f)))
		violated = "WD_DAMP must be finite and > 0";
	else if (SPATFILTER == 4 && (!isfinite(WD_DAMP1) || !(WD_DAMP1 > 0.0f)))
		violated = "WD_DAMP1 must be finite and > 0 with SPATFILTER 4";
	else if (SPATFILTER != 0 && (!isfinite(FC_END) || !(FC_END > 0.0f)))
		violated = "FC_END must be finite and > 0; without a filter it only sets the width";
	else if (SPATFILTER != 0 && OPT_STEP_SCALING == 0)
		violated = "OPT_STEP_SCALING must not be 0";
	if (violated) {
		char text[STRING_SIZE2];
		snprintf(text, sizeof(text), " P6-C1 smoothing: stage %d, SPATFILTER %d: %s. ", stage, SPATFILTER, violated);
		err(text);
	}
	if (INV_RHO_ITER <= ITERMAX || INV_QS_ITER <= ITERMAX)
		err(" P6-C1 gradient: only Vp and Vs are inverted: INV_RHO_ITER and INV_QS_ITER must be larger than ITERMAX in every stage. ");
	psv_topo_c1_select_check(stage, acq, nsrc, ntr);
	if (TIME_FILT) fc_filter = fmin(fc_filter, (double)FC_END);
}

/* the sponge should be two Rayleigh wavelengths wide at the lowest frequency
 * (docs/p6_c1_datenweg_01_contract.md, section 7); only a hint */
static void sponge_hint(const struct psv_topo_c1 *g, double *const model[3], FILE *fp) {
	double fastest = 0.0, width;
	int i, j;
	if (!isfinite(fc_filter)) return;
	for (i = 0; i < g->nx; i++) {
		double vp, vs, nu;
		size_t k;
		for (j = 0; j * g->dh < g->s_i[i] - 1.0e-9 * g->dh; j++);
		k = (size_t)j * g->nx + i;
		vp = model[0][k]; vs = model[1][k];
		nu = 0.5 * (vp * vp - 2.0 * vs * vs) / (vp * vp - vs * vs);
		fastest = fmax(fastest, vs * (0.862 + 1.14 * nu) / (1.0 + nu));
	}
	width = 2.0 * fastest / fc_level;
	if (g->sponge_w < width)
		fprintf(fp, " WARNING: the sponge (record 205) is %.6g m wide; two Rayleigh wavelengths at the lowest frequency of the inversion (%.6g Hz) are %.6g m. Edge reflections may disturb the low stages.\n",
		        g->sponge_w, fc_level, width);
}

/* once before stage 1: grid of the start model, fixed cells, storage */
void psv_topo_c1_fwi_begin(struct matPSV *matPSV, struct acq *acq, int nsrc) {
	extern int NX, NY, NT, RUN_MULTIPLE_SHOTS;
	extern FILE *FP;
	struct psv_topo_c1 grid, *g = &grid;
	double *model[3], xe, ye, edge;
	size_t k;
	int i, j, count;
	if (nsrc > 1 && !RUN_MULTIPLE_SHOTS)
		err(" P6-C1 gradient: RUN_MULTIPLE_SHOTS=1 is required with more than one source. ");
	fc_level = fc_filter;
	for (i = 1; i <= nsrc; i++) fc_level = fmin(fc_level, psv_topo_c1_min_frequency(acq, i, nsrc));
	psv_topo_c1_model(matPSV->ppi, matPSV->pu, matPSV->prho, model);
	vs_level = 0.0;
	for (k = 0; k < (size_t)NX * NY; k++) if (model[1][k] > vs_level) vs_level = model[1][k];
	psv_topo_c1_setup_model(g, model, vs_level, fc_level, FP, 0);
	count = psv_topo_c1_segments(g, NT);
	fixed_cell = (unsigned char *)malloc((size_t)NX * NY);
	if (!fixed_cell) err(" P6-C1 gradient: allocation of the fixed cells failed. ");
	xe = (g->nx - 1) * g->dh;
	ye = g->N * g->dh;
	edge = g->sponge_w - 1.0e-6 * g->dh;
	for (j = 0; j < NY; j++) for (i = 0; i < NX; i++) {
		double x = i * g->dh, y = j * g->dh;
		fixed_cell[(size_t)j * NX + i] = y < g->s_i[i] - 1.0e-9 * g->dh || x < edge || xe - x < edge || ye - y < edge;
	}
	fprintf(FP, " P6-C1 gradient: %d steps in %d segments; cells above the surface and in the sponge stay fixed\n", NT, count);
	sponge_hint(g, model, FP);
	fflush(FP);
	psv_topo_c1_free(g);
	psv_topo_c1_model_free(model);
}

/* j = 1..NY, i = 1..NX; 0 outside of this path */
int psv_topo_c1_fixed_cell(int j, int i) {
	extern int NX;
	return psv_topo_c1_fwi_active() && fixed_cell && fixed_cell[(size_t)(j - 1) * NX + i - 1];
}

/* 0 if the model violates Vp > Vs > 0, rho > 0 or the time step rule */
int psv_topo_c1_trial_valid(struct matPSV *matPSV) {
	struct psv_topo_c1 grid;
	double *model[3];
	int valid;
	psv_topo_c1_model(matPSV->ppi, matPSV->pu, matPSV->prho, model);
	valid = psv_topo_c1_setup_model(&grid, model, vs_level, fc_level, NULL, 1);
	if (valid) psv_topo_c1_free(&grid);
	psv_topo_c1_model_free(model);
	return valid;
}

/* J over all shots; with grad (three dense fields, zeroed) also its gradient */
static double all_shots(struct matPSV *matPSV, struct acq *acq, int iter, int nsrc, int ntr, double *const grad[3]) {
	extern int NT, NX, NY, QUELLART, QUELLTYPB, ORDER_SPIKE, READREC;
	extern float FC_SPIKE_1, FC_SPIKE_2;
	extern char JACOBIAN[STRING_SIZE];
	extern FILE *FP;
	struct psv_c1_problem p;
	double total = 0.0, *shot[3] = {NULL, NULL, NULL};
	size_t cells = (size_t)NX * NY, k;
	int ishot, c, n;
	memset(&p, 0, sizeof(p));
	p.acq = acq;
	p.nsrc = nsrc;
	p.vs_level = vs_level;
	psv_topo_c1_model(matPSV->ppi, matPSV->pu, matPSV->prho, p.model);
	if (grad) for (c = 0; c < 3; c++) {
		shot[c] = (double *)malloc(cells * sizeof(double));
		if (!shot[c]) err(" P6-C1 gradient: allocation of the shot gradient failed. ");
	}
	for (ishot = 1; ishot <= nsrc; ishot++) {
		char report[STRING_SIZE + 32];
		float **local;
		int nlocal = 0;
		p.ishot = ishot;
		p.ntr = ntr;
		if (READREC == 2) {
			int **recpos = receiver(FP, &p.ntr, ishot);
			free_imatrix(recpos, 1, 3, 1, p.ntr);
		}
		if (QUELLTYPB != 2) {
			p.ox = matrix(1, p.ntr, 1, NT);
			inseis(ishot, p.ox, p.ntr, NT, 1, iter);
		}
		if (QUELLTYPB != 3) {
			p.oy = matrix(1, p.ntr, 1, NT);
			inseis(ishot, p.oy, p.ntr, NT, 2, iter);
		}
		for (n = 1; n <= 8; n++) acq->srcpos1[n][1] = acq->srcpos[n][ishot];
		local = splitsrc(acq->srcpos1, &nlocal, 1);
		if (nlocal != 1) err(" P6-C1 gradient: a source lies outside the model. ");
		acq->signals = wavelet(local, nlocal, ishot);
		if (QUELLART == 6) apply_tdfilt(acq->signals, nlocal, NT, ORDER_SPIKE, FC_SPIKE_2, FC_SPIKE_1);
		psv_topo_c1_select_shot(&p, nlocal);
		if (grad) {
			for (c = 0; c < 3; c++) memset(shot[c], 0, cells * sizeof(double));
			snprintf(report, sizeof(report), "%s.topo_c1.shot%d", JACOBIAN, ishot);
			total += psv_topo_c1_gradient(&p, shot, report);
			for (c = 0; c < 3; c++) {
				for (k = 0; k < cells; k++) grad[c][k] += shot[c][k];
				visco_psv_exact_direction_add_shot(acq, ishot, c, shot[c], (size_t)NX, 0);
			}
		} else total += psv_topo_c1_objective(&p);
		free_matrix(acq->signals, 1, nlocal, 1, NT);
		acq->signals = NULL;
		free_matrix(local, 1, 8, 1, nlocal);
		if (p.ox) free_matrix(p.ox, 1, p.ntr, 1, NT);
		if (p.oy) free_matrix(p.oy, 1, p.ntr, 1, NT);
		free(p.weight);
	}
	for (c = 0; c < 3; c++) free(shot[c]);
	psv_topo_c1_model_free(p.model);
	return total;
}

/* objective of a trial model of the line search */
double psv_topo_c1_fwi_objective(struct matPSV *matPSV, struct acq *acq, int iter, int nsrc, int ntr) {
	extern FILE *FP;
	double t0 = MPI_Wtime(), value = all_shots(matPSV, acq, iter, nsrc, ntr, NULL);
	fprintf(FP, " P6-C1: iteration %d, trial model: J %.10e, %d shots in %.1f s\n", iter, value, nsrc, MPI_Wtime() - t0);
	fflush(FP);
	return value;
}

/* objective and gradient; the gradient goes to waveconv (Vp), waveconv_u (Vs)
 * and waveconv_rho, on request also to <JACOBIAN>.raw.{vp,vs,rho} */
double psv_topo_c1_fwi_gradient(struct matPSV *matPSV, struct fwiPSV *fwiPSV, struct acq *acq, int iter, int nsrc, int ntr) {
	extern int NX, NY;
	extern char JACOBIAN[STRING_SIZE];
	extern FILE *FP;
	static const char *name[3] = {"vp", "vs", "rho"};
	const char *flag = getenv("DENISE_PSV_EXACT_VISCO_GRADIENT");
	float **out[3];
	double *grad[3], value, t0 = MPI_Wtime();
	int c, i, j;
	out[0] = fwiPSV->waveconv; out[1] = fwiPSV->waveconv_u; out[2] = fwiPSV->waveconv_rho;
	init_grad(fwiPSV->waveconv_qp_exact);
	init_grad(fwiPSV->waveconv_qs_exact);
	visco_psv_exact_direction_begin_gradient();
	for (c = 0; c < 3; c++) {
		init_grad(out[c]);
		grad[c] = (double *)calloc((size_t)NX * NY, sizeof(double));
		if (!grad[c]) err(" P6-C1 gradient: allocation of the gradient failed. ");
	}
	value = all_shots(matPSV, acq, iter, nsrc, ntr, grad);
	for (c = 0; c < 3; c++) {
		for (j = 0; j < NY; j++) for (i = 0; i < NX; i++) out[c][j + 1][i + 1] = (float)grad[c][(size_t)j * NX + i];
		free(grad[c]);
		if (flag && strcmp(flag, "1") == 0) {
			char path[STRING_SIZE + 32];
			int good = 1;
			FILE *fp;
			snprintf(path, sizeof(path), "%s.raw.%s", JACOBIAN, name[c]);
			fp = fopen(path, "wb");
			if (!fp) err(" P6-C1 gradient: the raw gradient could not be written. ");
			for (i = 1; i <= NX; i++) for (j = 1; j <= NY; j++) good &= fwrite(&out[c][j][i], sizeof(float), 1, fp) == 1;
			if (fclose(fp) != 0 || !good) err(" P6-C1 gradient: the raw gradient could not be written. ");
		}
	}
	fprintf(FP, " P6-C1: iteration %d, gradient: J %.17g, %d shots in %.1f s\n", iter, value, nsrc, MPI_Wtime() - t0);
	fflush(FP);
	return value;
}
