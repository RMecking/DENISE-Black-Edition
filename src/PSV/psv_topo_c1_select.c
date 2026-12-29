/*------------------------------------------------------------------------
 *  P6-C1-DATENWEG-01: which data enter the objective of the curvilinear P/SV
 *  inversion (docs/p6_c1_datenweg_01_contract.md): filter of the stage, time
 *  window, offset mute, removed traces, component.
 *
 *  J = 1/2 sum (W (s - B d))^2.  B, the stage filter, acts on source signal
 *  and observed data; W(k, n) = 0 or the window of the flat path
 *  (visco_psv_exact_data_selection.c).  Both are formed anew for every
 *  evaluation from the parameters of the current stage.
 *  ----------------------------------------------------------------------*/

#include <ctype.h>
#include "fd.h"
#include "psv_topo_c1.h"

#define TEXT 512
#define TIE 1.0e-3             /* distances this close to OFFSETC (in DH) are equal to it */

/* receivers of one shot, [1..ntr]; read once, before stage 1 */
struct receivers {
	int ntr;
	double *offset;            /* straight distance to the source */
	double *pick;              /* NULL until a stage has a window */
	int *killed;
};
static struct receivers *shots = NULL;
static int nshots = 0;

static int selects(void) {
	extern int TIMEWIN, OFFSET_MUTE, TRKILL;
	return TIMEWIN != 0 || OFFSET_MUTE != 0 || TRKILL != 0;
}

static int kept(const struct receivers *s, int k) {
	extern int OFFSET_MUTE;
	extern float OFFSETC, DH;
	double c = (double)OFFSETC, tie = TIE * (double)DH;
	if (s->killed[k]) return 0;
	if (OFFSET_MUTE == 1) return s->offset[k] < c - tie;
	if (OFFSET_MUTE == 2) return s->offset[k] > c + tie;
	return 1;
}

/* 1 if nothing but blanks is left in the line */
static int line_end(FILE *fp) {
	int c;
	do c = fgetc(fp); while (c == ' ' || c == '\t' || c == '\r');
	if (c == '\n' || c == EOF) return 1;
	ungetc(c, fp);
	return 0;
}

/* TRKILL_FILE: one line per shot, one number per receiver of this shot */
static void read_killed(void) {
	extern char TRKILL_FILE[STRING_SIZE];
	char text[TEXT];
	int s, k, good, c;
	FILE *fp = fopen(TRKILL_FILE, "r");
	if (!fp) err(" P6-C1 gradient: TRKILL_FILE could not be opened. ");
	for (s = 0; s < nshots; s++) {
		for (good = 1, k = 1; good && k <= shots[s].ntr; k++) {
			int *value = &shots[s].killed[k];
			good = !line_end(fp) && fscanf(fp, "%d", value) == 1 && (*value == 0 || *value == 1);
		}
		if (!good || !line_end(fp)) {
			snprintf(text, TEXT, " P6-C1 gradient: line %d of TRKILL_FILE must hold %d numbers 0 or 1, one for each receiver of shot %d. ", s + 1, shots[s].ntr, s + 1);
			err(text);
		}
	}
	while ((c = fgetc(fp)) != EOF) if (!isspace(c)) {
		snprintf(text, TEXT, " P6-C1 gradient: TRKILL_FILE has more than one line for each of the %d shots. ", nshots);
		err(text);
	}
	fclose(fp);
}

static void open_receivers(const struct acq *acq, int nsrc, int ntr) {
	extern int READREC, TRKILL;
	extern FILE *FP;
	int s, k;
	shots = (struct receivers *)calloc((size_t)nsrc, sizeof(*shots));
	if (!shots) err(" P6-C1 gradient: allocation of the data selection failed. ");
	nshots = nsrc;
	for (s = 0; s < nsrc; s++) {
		struct receivers *r = &shots[s];
		double *xy, x = (double)acq->srcpos[1][s + 1], y = (double)acq->srcpos[2][s + 1];
		r->ntr = ntr;
		if (READREC == 2) {
			int **recpos = receiver(FP, &r->ntr, s + 1);
			free_imatrix(recpos, 1, 3, 1, r->ntr);
		}
		xy = psv_topo_c1_receivers(s + 1, r->ntr);
		r->offset = dvector(1, r->ntr);
		r->killed = ivector(1, r->ntr);
		for (k = 1; k <= r->ntr; k++) {
			r->offset[k] = hypot(xy[2 * k - 2] - x, xy[2 * k - 1] - y);
			r->killed[k] = 0;
		}
		free(xy);
	}
	if (TRKILL) read_killed();
}

/* settings and files of one stage; called for all stages before stage 1 */
void psv_topo_c1_select_check(int stage, const struct acq *acq, int nsrc, int ntr) {
	extern int TIME_FILT, ORDER, TIMEWIN, OFFSET_MUTE;
	extern float FC_START, FC_END, DT, GAMMA, TWLENGTH_MINUS, TWLENGTH_PLUS, OFFSETC;
	char text[TEXT];
	int s, k, count = 0;
	if (TIME_FILT != 0 && TIME_FILT != 1)
		err(" P6-C1 gradient: TIME_FILT must be 0 or 1. ");
	if (TIME_FILT && (ORDER < 1 || !(FC_START >= 0.0f) || !(FC_START < FC_END) || !(FC_END < 0.5f / DT)))
		err(" P6-C1 gradient: TIME_FILT=1 requires ORDER >= 1 and 0 <= FC_START < FC_END < 0.5/DT. ");
	if (TIMEWIN != 0 && TIMEWIN != 1)
		err(" P6-C1 gradient: TIMEWIN must be 0 or 1 (a constant window is a pick file with equal times). ");
	if (TIMEWIN && (!isfinite(GAMMA) || !isfinite(TWLENGTH_MINUS) || !isfinite(TWLENGTH_PLUS)
	    || GAMMA < 0.0f || TWLENGTH_MINUS < 0.0f || TWLENGTH_PLUS < 0.0f))
		err(" P6-C1 gradient: TIMEWIN=1 requires finite GAMMA, TWIN- and TWIN+ >= 0. ");
	if (OFFSET_MUTE < 0 || OFFSET_MUTE > 2)
		err(" P6-C1 gradient: OFFSET_MUTE must be 0, 1 or 2. ");
	if (OFFSET_MUTE && (!isfinite(OFFSETC) || OFFSETC <= 0.0f))
		err(" P6-C1 gradient: OFFSET_MUTE requires OFFSETC > 0. ");
	if (!selects()) return;
	if (!shots) open_receivers(acq, nsrc, ntr);
	for (s = 0; s < nshots; s++) {
		struct receivers *r = &shots[s];
		if (TIMEWIN && !r->pick) {
			r->pick = dvector(1, r->ntr);
			visco_psv_exact_read_picks(s + 1, r->ntr, r->pick);
		}
		for (k = 1; k <= r->ntr; k++) count += kept(r, k);
	}
	if (count == 0) {
		snprintf(text, TEXT, " P6-C1 gradient: the data selection of stage %d removes every trace. ", stage);
		err(text);
	}
}

/* one line at the start of a stage, if anything is selected */
void psv_topo_c1_select_report(int stage) {
	extern int TIME_FILT, ORDER, TIMEWIN, OFFSET_MUTE, TRKILL, QUELLTYPB;
	extern float FC_START, FC_END, GAMMA, TWLENGTH_MINUS, TWLENGTH_PLUS, OFFSETC;
	extern FILE *FP;
	int s, k, count = 0, all = 0;
	if (!TIME_FILT && !selects() && QUELLTYPB == 1) return;
	fprintf(FP, " P6-C1 data: stage %d, components %s, ", stage, QUELLTYPB == 1 ? "vx and vy" : QUELLTYPB == 2 ? "vy" : "vx");
	if (TIME_FILT) fprintf(FP, "filter %g to %g Hz of order %d", FC_START, FC_END, ORDER);
	else fprintf(FP, "no filter");
	if (TIMEWIN) fprintf(FP, ", window -%g to +%g s with GAMMA %g", TWLENGTH_MINUS, TWLENGTH_PLUS, GAMMA);
	if (OFFSET_MUTE) fprintf(FP, ", offsets %s %g m muted", OFFSET_MUTE == 1 ? ">=" : "<=", OFFSETC);
	if (TRKILL) fprintf(FP, ", TRKILL");
	if (selects()) {
		for (s = 0; s < nshots; s++) for (k = 1; k <= shots[s].ntr; k++) { count += kept(&shots[s], k); all++; }
		fprintf(FP, ", %d of %d receivers left", count, all);
	}
	fprintf(FP, "\n");
	fflush(FP);
}

/* the data of one shot for the current stage: filters the source signal and
 * the observed data in place and forms the weights */
void psv_topo_c1_select_shot(struct psv_c1_problem *p, int nlocal) {
	extern int NT, TIME_FILT, ORDER;
	extern float FC_START, FC_END;
	const struct receivers *r = NULL;
	int k, n;
	p->weight = NULL;
	if (TIME_FILT) {
		apply_tdfilt(p->acq->signals, nlocal, NT, ORDER, FC_END, FC_START);
		if (p->ox) apply_tdfilt(p->ox, p->ntr, NT, ORDER, FC_END, FC_START);
		if (p->oy) apply_tdfilt(p->oy, p->ntr, NT, ORDER, FC_END, FC_START);
	}
	if (!TIME_FILT && !selects()) return;
	if (selects()) {
		r = &shots[p->ishot - 1];
		if (r->ntr != p->ntr) err(" P6-C1 gradient: the number of receivers of a shot has changed. ");
	}
	p->weight = (double *)malloc((size_t)p->ntr * NT * sizeof(double));
	if (!p->weight) err(" P6-C1 gradient: allocation of the data weights failed. ");
	for (k = 0; k < p->ntr; k++) {
		int use = !r || kept(r, k + 1);
		double pick = r && r->pick ? r->pick[k + 1] : 0.0;
		for (n = 0; n < NT; n++)
			p->weight[(size_t)k * NT + n] = use ? visco_psv_exact_sample_weight(n + 1, NT, pick) : 0.0;
	}
}
