/*------------------------------------------------------------------------
 *  P6-C1-VORWAERTS-01: elastic P/SV forward run over smooth topography on a
 *  terrain-following SBP grid (docs/p6_c1_vorwaerts_01_contract.md).
 *
 *  Own arrays are 0-based and double.  Field rows carry PSV_C1_PAD zero
 *  columns on both sides, which are never written: fields outside are 0.
 *  Rows r: eta_j = j DH, j = 0..N (sxx, syy, vx); rows h: 0, DH/2, ..,
 *  N DH, m = 0..N+1 (vy, sxy).
 *  ----------------------------------------------------------------------*/
#ifndef PSV_TOPO_C1_H
#define PSV_TOPO_C1_H

#include <stdio.h>

#define PSV_C1_PAD 4
#define PSV_C1_WIDTH 8

/* sparse eta operator: row k uses input rows first[k] .. first[k]+len[k]-1 */
struct psv_c1_op {
	int nrow;
	int *first, *len;
	double (*v)[PSV_C1_WIDTH];
};

struct psv_c1_point {          /* bilinear weights to four nodes */
	int j[4], i[4];
	double w[4];
};

struct psv_topo_c1 {
	int nx, N, nr, nh, stride;
	double dh, dt;
	/* SBP operators, scaled with 1/DH where they differentiate */
	double *H, *Hh;
	struct psv_c1_op D, Dh, P, Ph, Dm, Dhm;
	/* height profile: natural cubic spline of s(x), x relative to node 1 */
	int np;
	double *px, *ps, *pm;
	/* geometry: surface depth s, slope ds at nodes and half nodes */
	double *s_i, *s_h, *ds_i, *ds_h;
	double *eta_r, *eta_h, *w_r, *w_h, *dw_r, *dw_h;
	double eta_d, h_max, s_max, slope_max, radius_min, j_min;
	int cross;                  /* h and r rows < cross carry the metric term */
	int stretched;              /* J differs from 1 somewhere */
	/* material: 1/(rho J) at vx, vy; moduli at the stress nodes; times DT
	 * after psv_topo_c1_scale_dt */
	double *vp, *vs, *rho;      /* at the stress nodes */
	double *bx, *by, *c11, *c12, *c66;
	double vp_max, omega, dt_max;
	/* sponge */
	double sponge_w, sponge_rate;
	double *sp_i, *sp_h, *sp_r, *sp_rh;
	/* fields */
	double *vx, *vy, *sxx, *syy, *sxy;
	/* work rows */
	double *q1, *q2, *a, *b, *t1, *t2, *line, *line2;
};

static inline double *psv_c1_row(const struct psv_topo_c1 *g, double *field, int j) {
	return field + (size_t)j * (size_t)g->stride + PSV_C1_PAD;
}

/* verification only: if set, the unrounded samples vx, vy of receiver k,
 * sample n go to [2 (k NT + n)] and [2 (k NT + n) + 1], both 0-based */
extern double *psv_topo_c1_traces;

/* psv_topo_c1_sbp.c */
void psv_c1_sbp_build(struct psv_topo_c1 *g);
void psv_c1_sbp_free(struct psv_topo_c1 *g);

/* psv_topo_c1_setup.c */
void psv_topo_c1_check_config(void);
void psv_topo_c1_setup(struct psv_topo_c1 *g, float **vp, float **vs, float **rho,
                       double fc_min, FILE *fp);
void psv_topo_c1_free(struct psv_topo_c1 *g);
double psv_topo_c1_surface(const struct psv_topo_c1 *g, double x, double *slope);
double psv_topo_c1_eta(const struct psv_topo_c1 *g, double x, double y);
double psv_topo_c1_normal_depth(const struct psv_topo_c1 *g, double x, double y);

/* psv_topo_c1_step.c */
void psv_topo_c1_scale_dt(struct psv_topo_c1 *g, double dt);
void psv_topo_c1_velocity(struct psv_topo_c1 *g);
void psv_topo_c1_stress(struct psv_topo_c1 *g);
void psv_topo_c1_sponge(struct psv_topo_c1 *g);
double psv_topo_c1_stress_energy(struct psv_topo_c1 *g);
double psv_topo_c1_kinetic(struct psv_topo_c1 *g, const double *vx_old, const double *vy_old);
double psv_topo_c1_norm_bound(struct psv_topo_c1 *g);

#endif
