/* PSV-OPT-WERKZEUGE-01: pure helpers of the optimizer tools of the exact
 * visco-PSV FWI (docs/psv_opt_werkzeuge_01.md).  No MPI, no DENISE globals,
 * no err(); used by the direction builder, the line search and the rule
 * harness of the tests.
 *
 *   W1  depth weight below the top of the solid (records 141-145)
 *   W2  receiver-line term of the illumination preconditioner (record 138 = 2)
 *   W3  parabolic line search with enlargement (record 199)
 *   W4  per-class step scaling (OPT_STEP_SCALING = 4) lives in the builder
 *       and in the L-BFGS unit. */
#ifndef VISCO_PSV_EXACT_OPT_TOOLS_H
#define VISCO_PSV_EXACT_OPT_TOOLS_H

/* W1: weight at depth z >= 0 below the column top (metres), as the SH
 * topography taper and its depth gain (docs/sh_precond_topo_01_contract.md
 * section 5/5a), combined as there:
 *   T(z) = f + (1 - f) sin^2(pi z / (2 L)) for z < L, 1 for z >= L;
 *   G(z) = 1 for z <= L, (min(z, clip) / L)^p below; G = 1 for p = 0;
 *   W    = (float)((double)(float)T * (double)(float)G).
 * Returns -1.0f on invalid arguments (L > 0, 0 < f < 1, p >= 0, clip >= L
 * for p > 0, z >= 0, all finite). */
float visco_psv_exact_topo_weight(double z, double length, double floor_value,
                                  double exponent, double clip);

/* W2: receiver-line term of SH-PRECOND-01 mode 2 (legacy EPRECOND = 3
 * structure), in global grid cells: asinh((x_max - I) / J) -
 * asinh((x_min - I) / J), stored as float.  J >= 1. */
float visco_psv_exact_receiver_line_term(int gi, int gj, double x_min,
                                         double x_max);

/* W3: vertex of the parabola through (x0,f0), (x1,f1), (x2,f2) with
 * x0 < x1 < x2.  Returns 1 and *vertex if the parabola is convex (second
 * divided difference > 0, finite), the vertex is finite, lies strictly
 * inside (x0, x2) and differs from x0, x1 and x2 by more than 1e-6 * x1
 * (vertex rounded to binary32 like every trial step);
 * else 0 and *vertex unchanged. */
int visco_psv_exact_ls_parabola_vertex(double x0, double f0, double x1,
                                       double f1, double x2, double f2,
                                       double *vertex);

#define VISCO_PSV_EXACT_LS_PARABOLA_MAX 64

enum { VISCO_PSV_EXACT_LS_PHASE_BACKTRACK = 0,  /* initial trial, halving */
       VISCO_PSV_EXACT_LS_PHASE_ENLARGE = 1,    /* accepted, step grows */
       VISCO_PSV_EXACT_LS_PHASE_PARABOLA = 2,   /* the vertex trial runs */
       VISCO_PSV_EXACT_LS_PHASE_DONE = 3 };

/* State of the W3 search.  Trials in evaluation order; evaluated = 1 if the
 * objective was computed (finite), accepted = 1 if it satisfied the
 * acceptance rule of the projected line search (Armijo, P-2b D1). */
struct visco_psv_exact_ls_parabola {
    double j0, factor;
    int phase, count, best, vertex_index;
    double alpha[VISCO_PSV_EXACT_LS_PARABOLA_MAX];
    double objective[VISCO_PSV_EXACT_LS_PARABOLA_MAX];
    int evaluated[VISCO_PSV_EXACT_LS_PARABOLA_MAX];
    int accepted[VISCO_PSV_EXACT_LS_PARABOLA_MAX];
};

void visco_psv_exact_ls_parabola_begin(struct visco_psv_exact_ls_parabola *s,
                                       double j0, double factor);

/* Records one trial and decides the next.  Returns 1 with *next_alpha for
 * a further trial, 0 if the search ends; s->best is always the index of
 * the accepted trial with the smallest objective (the first on ties), or
 * -1 if no trial was accepted.  Rules (docs/psv_opt_werkzeuge_01.md, W3):
 *  BACKTRACK  not accepted: next = alpha / factor (the P-2b rule).
 *             accepted as the first trial: ENLARGE, next = alpha * factor.
 *             accepted after a rejected trial with an objective: vertex of
 *             (0, j0), (alpha, J), (previous alpha, previous J) -> PARABOLA;
 *             otherwise end.
 *  ENLARGE    accepted and J < J(best): best = this, next = alpha * factor.
 *             otherwise: vertex of (trial before best, or (0, j0)), best,
 *             this trial (if it has an objective) -> PARABOLA; else end.
 *  PARABOLA   end.
 * The caller bounds the number of trials (STEPMAX + 1); the state ends
 * by itself at VISCO_PSV_EXACT_LS_PARABOLA_MAX trials. */
int visco_psv_exact_ls_parabola_next(struct visco_psv_exact_ls_parabola *s,
                                     double alpha, int evaluated,
                                     double objective, int accepted,
                                     double *next_alpha);

/* 1-based number of the vertex trial for the reports; 0 if none ran, also
 * when the caller's trial budget ended the search before it. */
int visco_psv_exact_ls_parabola_vertex_trial(
        const struct visco_psv_exact_ls_parabola *s);

#endif
