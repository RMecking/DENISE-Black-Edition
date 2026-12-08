/*------------------------------------------------------------------------
 *  PSV-P-5 record 184 FLUID_CONTACT: flat fluid/solid contact (seafloor).
 *
 *  With FLUID_CONTACT = 1 a cell is fluid exactly when vs == 0.  The
 *  contact itself needs no new stencil: mu = 0 in the fluid makes the
 *  averaged corner modulus (av_mue.c) vanish on the vy/sxy row between the
 *  last fluid row and the first solid row, so sxy = 0 there, vy stays
 *  continuous (face density) and vx may slip.  This module only classifies
 *  the cells while the model is read, enforces the admissible geometry
 *  (one flat seafloor row, no fluid below solid), the fluid material
 *  (vp > 0, rho > 0, Qp = Qs = 0, i.e. lossless) and the receiver rows.
 *
 *  Every rank reads the complete model file, so the classification is
 *  global and identical on all ranks without communication.
 *  ----------------------------------------------------------------------*/

#include "fd.h"

static int *first_solid = NULL;   /* per global column, 0 = none yet */
static int column_count = 0;
static int seafloor_row = 0;      /* global first solid row, 0 = no fluid */
static long fluid_cells = 0;

void psv_fluid_contact_begin(void) {
	extern int NXG;
	int i;
	free(first_solid);
	column_count = NXG;
	first_solid = (int *)malloc(((size_t)NXG + 1U) * sizeof(int));
	if (first_solid == NULL)
		err(" PSV-P-5 FLUID_CONTACT: allocation of the column table failed. ");
	for (i = 0; i <= NXG; i++) first_solid[i] = 0;
	seafloor_row = 0;
	fluid_cells = 0;
}

/* i, j: global indices (1..NXG, 1..NYG), visited column by column with j
 * increasing.  Returns 1 for a fluid cell. */
int psv_fluid_contact_cell(int i, int j, float vp, float vs, float rho,
                           float qp, float qs) {
	char text[STRING_SIZE * 2];
	if (vs != 0.0f) {
		if (first_solid[i] == 0) first_solid[i] = j;
		return 0;
	}
	if (first_solid[i] != 0) {
		snprintf(text, sizeof(text),
			" PSV-P-5 FLUID_CONTACT=1: fluid cell (vs = 0) below solid at gi %d, gj %d (first solid row %d); only one flat water layer above the seafloor is supported. ",
			i, j, first_solid[i]);
		err(text);
	}
	if (!(vp > 0.0f) || !(rho > 0.0f) || qp != 0.0f || qs != 0.0f) {
		snprintf(text, sizeof(text),
			" PSV-P-5 FLUID_CONTACT=1: fluid cell gi %d, gj %d needs vp > 0, rho > 0 and Qp = Qs = 0 (lossless water); found vp %.9g, rho %.9g, Qp %.9g, Qs %.9g. ",
			i, j, (double)vp, (double)rho, (double)qp, (double)qs);
		err(text);
	}
	fluid_cells++;
	return 1;
}

void psv_fluid_contact_end(void) {
	extern int NYG, FDORDER, MYID, MODE;
	extern FILE *FP;
	char text[STRING_SIZE * 2];
	int i;
	int fluid_only = (fluid_cells > 0);
	for (i = 1; i <= column_count && fluid_only; i++)
		if (first_solid[i] != 0) fluid_only = 0;
	if (fluid_cells == 0 || fluid_only) {
		/* no contact: an all-solid or an all-fluid (acoustic) model */
		seafloor_row = 0;
	} else {
		for (i = 1; i <= column_count; i++) {
			if (first_solid[i] == 0) {
				snprintf(text, sizeof(text),
					" PSV-P-5 FLUID_CONTACT=1: column gi %d contains only fluid; the seafloor must lie inside the model in every column. ", i);
				err(text);
			}
			if (first_solid[i] != first_solid[1]) {
				snprintf(text, sizeof(text),
					" PSV-P-5 FLUID_CONTACT=1: the seafloor is not flat (first solid row %d in column 1, %d in column %d). ",
					first_solid[1], first_solid[i], i);
				err(text);
			}
		}
		seafloor_row = first_solid[1];
		if (seafloor_row < 2 || seafloor_row > NYG)
			err(" PSV-P-5 FLUID_CONTACT=1: invalid seafloor row. ");
	}
	if (fluid_only && MODE == 1)
		err(" PSV-P-5 FLUID_CONTACT=1: the model contains only fluid; the inversion (MODE=1) needs a solid below the water. ");
	if (MYID == 0) {
		if (seafloor_row)
			fprintf(FP, " PSV-P-5 fluid contact: on, flat seafloor at global row %d (first solid row, %ld fluid cells), FDORDER %d.\n",
			        seafloor_row, fluid_cells, FDORDER);
		else if (fluid_only)
			fprintf(FP, " PSV-P-5 fluid contact: on, fluid only (%ld cells, no seafloor), FDORDER %d.\n",
			        fluid_cells, FDORDER);
		else
			fprintf(FP, " PSV-P-5 fluid contact: on, no fluid cells (vs = 0) in the model, FDORDER %d.\n",
			        FDORDER);
		fflush(FP);
	}
}

int psv_fluid_contact_seafloor_row(void) {
	return seafloor_row;
}

/* 1 if the global row gj (1..NYG) is a fluid row (record 184 = 1).  The
 * seafloor is flat, so the fluid cells are exactly the rows above it; the
 * exact FWI keeps all five parameters of these cells fixed. */
int psv_fluid_contact_fluid_row(int gj) {
	extern int FLUID_CONTACT;
	if (FLUID_CONTACT != 1 || fluid_cells == 0) return 0;
	if (seafloor_row == 0) return 1;          /* fluid only */
	return gj < seafloor_row;
}

/* Receivers record vx, vy on the solid side only: rows inside the water
 * would see the slip velocity vx of the fluid, which this package does not
 * define as an observable. */
void psv_fluid_contact_check_receivers(int **recpos, int ntr) {
	extern int FLUID_CONTACT;
	char text[STRING_SIZE * 2];
	int k;
	if (FLUID_CONTACT != 1 || seafloor_row == 0 || recpos == NULL) return;
	for (k = 1; k <= ntr; k++) {
		if (recpos[2][k] < seafloor_row) {
			snprintf(text, sizeof(text),
				" PSV-P-5 FLUID_CONTACT=1: receiver %d lies in the water (global row %d, seafloor row %d); receivers must be in solid rows. ",
				k, recpos[2][k], seafloor_row);
			err(text);
		}
	}
}
