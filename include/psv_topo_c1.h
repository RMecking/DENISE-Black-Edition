/*------------------------------------------------------------------------
 *  P6-C1-VORWAERTS-01: elastic P/SV forward run over smooth topography on a
 *  terrain-following SBP grid (docs/p6_c1_vorwaerts_01_contract.md).
 *
 *  Own arrays are 0-based and double.  Field rows carry PSV_C1_PAD zero
 *  columns on both sides, which are never written: fields outside are 0.
 *  Rows r: eta_j = j DH, j = 0..N (sxx, syy, vx); rows h: 0, DH/2, ..,
 *  N DH, m = 0..N+1 (vy, sxy).
 *
 *  P6-C1-GRADIENT-01: objective and exact discrete gradient of the same run
 *  (docs/p6_c1_gradient_01_contract.md); filter, windows and mutes of its
 *  data: docs/p6_c1_datenweg_01_contract.md.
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
	/* strain and force (stress divergence and load of the surface) of the
	 * current step are also stored here if set */
	double *exx, *eyy, *gxy, *kx, *ky;
	/* work rows */
	double *q1, *q2, *a, *b, *t1, *t2, *line, *line2, *line3, *line4;
};

/* one shot on the grid; source k = 1..ns, step n = 1..NT.  Explosion: rate[k][n]
 * and its stress nodes src[k-1].  Force on the surface: rate[k][n] in N/m, its
 * direction and its nodes of vx and vy in force[k-1], active = 1 */
struct psv_c1_force {
	int active;
	double x, y;
	struct psv_c1_point at_vx, at_vy;
};
struct psv_c1_shot {
	int ishot, ns, ntr;
	double **rate;
	struct psv_c1_point *src, *rx, *ry;
	struct psv_c1_force *force;
};

/* what one evaluation of the objective needs; model: dense double arrays
 * [row * nx + column] (Vp, Vs, rho); vs_level: largest Vs for the rule on
 * the level surface, 0 = of this model; ox, oy: observed data [1..ntr][1..NT],
 * filtered as the source signal, NULL = component not used; weight: factor of
 * the residual of receiver k, sample n + 1 at [k NT + n], NULL = 1 */
struct psv_c1_problem {
	double *model[3], vs_level;
	struct acq *acq;
	int ishot, nsrc, ntr;
	float **ox, **oy;
	double *weight;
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
/* the same for a dense double model; vs_level as above; fp may be NULL.
 * trial: returns 0 instead of aborting if the model is not admissible */
int psv_topo_c1_setup_model(struct psv_topo_c1 *g, double *const model[3], double vs_level,
                            double fc_min, FILE *fp, int trial);
void psv_topo_c1_model(float **vp, float **vs, float **rho, double *model[3]);
void psv_topo_c1_model_free(double *model[3]);
int psv_topo_c1_resample(const struct psv_topo_c1 *g, int j, int i, double *b);
void psv_topo_c1_free(struct psv_topo_c1 *g);
double psv_topo_c1_surface(const struct psv_topo_c1 *g, double x, double *slope);
double psv_topo_c1_eta(const struct psv_topo_c1 *g, double x, double y);
double psv_topo_c1_normal_depth(const struct psv_topo_c1 *g, double x, double y);

/* psv_topo_c1.c */
double *psv_topo_c1_receivers(int ishot, int ntr);
double psv_topo_c1_min_frequency(const struct acq *acq, int ishot, int nsrc);
FILE *psv_topo_c1_report(const struct psv_topo_c1 *g, const char *name);
void psv_topo_c1_shot_open(struct psv_c1_shot *s, const struct psv_topo_c1 *g, const struct acq *acq,
                           int ishot, int nsrc, int ntr, FILE *out);
void psv_topo_c1_shot_close(struct psv_c1_shot *s);
void psv_topo_c1_surface_force(struct psv_topo_c1 *g, const struct psv_c1_shot *s, int n);
void psv_topo_c1_finish_step(struct psv_topo_c1 *g, const struct psv_c1_shot *s, int n);
void psv_topo_c1_pick(struct psv_topo_c1 *g, const struct psv_c1_shot *s, int k, double *u, double *v);

/* psv_topo_c1_adjoint.c */
double psv_topo_c1_objective(const struct psv_c1_problem *p);
double psv_topo_c1_gradient(const struct psv_c1_problem *p, double *const grad[3], const char *report);
void psv_topo_c1_inject(struct psv_topo_c1 *g, const struct psv_c1_shot *s, const double *r, int n);
void psv_topo_c1_model_gradient(const struct psv_topo_c1 *g, double *const sum[5], double *const grad[3]);
int psv_topo_c1_segments(const struct psv_topo_c1 *g, int nt);

/* psv_topo_c1_select.c */
void psv_topo_c1_select_check(int stage, const struct acq *acq, int nsrc, int ntr);
void psv_topo_c1_select_shot(struct psv_c1_problem *p, int nlocal);

/* psv_topo_c1_step.c */
void psv_topo_c1_scale_dt(struct psv_topo_c1 *g, double dt);
void psv_topo_c1_velocity(struct psv_topo_c1 *g);
void psv_topo_c1_stress(struct psv_topo_c1 *g);
void psv_topo_c1_sponge(struct psv_topo_c1 *g);
double psv_topo_c1_stress_energy(struct psv_topo_c1 *g);
double psv_topo_c1_kinetic(struct psv_topo_c1 *g, const double *vx_old, const double *vy_old);
double psv_topo_c1_norm_bound(struct psv_topo_c1 *g);

#endif
