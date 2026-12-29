/* PSV-P-2 L-BFGS direction (docs/psv_p2_search_direction.md, section 3.4). */
#ifndef VISCO_PSV_EXACT_LBFGS_H
#define VISCO_PSV_EXACT_LBFGS_H

#include <mpi.h>

#define VISCO_PSV_EXACT_LBFGS_CLASSES 2      /* vp, vs */
#define VISCO_PSV_EXACT_LBFGS_MAX_MEMORY 20

enum { VISCO_PSV_EXACT_LBFGS_SD_EMPTY = 0,     /* no pair: fallback kept */
       VISCO_PSV_EXACT_LBFGS_SD_FALLBACK = 2,  /* descent guard failed */
       VISCO_PSV_EXACT_LBFGS_DIRECTION = 3 };
enum { VISCO_PSV_EXACT_LBFGS_PAIR_NONE = 0,
       VISCO_PSV_EXACT_LBFGS_PAIR_STORED = 1,
       VISCO_PSV_EXACT_LBFGS_PAIR_SKIPPED = 2 };

struct visco_psv_exact_lbfgs_request {
   MPI_Comm comm;
   int nx, ny;                                        /* as at stage start */
   float **base[VISCO_PSV_EXACT_LBFGS_CLASSES];       /* current base model */
   float **gradient[VISCO_PSV_EXACT_LBFGS_CLASSES];   /* G: tapered or raw sum */
   float **raw[VISCO_PSV_EXACT_LBFGS_CLASSES];        /* raw gradient of J */
   float **mask;                                      /* exactly 0.0f / 1.0f */
   float **precond;                                   /* P > 0, or NULL: 1 */
   double model_max[VISCO_PSV_EXACT_LBFGS_CLASSES];   /* masked max |m_c| */
   float **step[VISCO_PSV_EXACT_LBFGS_CLASSES];       /* in: fallback; out */
   /* P-2b.3 (OPT_BOUNDS = 1); both zero/NULL keep the P-2 behaviour */
   float **blocked[VISCO_PSV_EXACT_LBFGS_CLASSES];    /* 1.0f: cell blocked
                                                          this iteration; or NULL */
   int raw_pairs;                                     /* y from raw, not G */
   /* PSV-OPT-WERKZEUGE-01 W4: 0 = one output scaling kappa for both classes
    * (P-2); 1 = kappa_c per class, max|step_c| / model_max_c = 1 each */
   int per_class_kappa;
   /* P6-C1-GLAETTUNG-01: optional symmetric operator S_c of the initial metric
    * H0 = D^(1/2) S D^(1/2), D = precond; applied in place to the field of one
    * class in the layout (j-1)*nx + (i-1), collective, 0 on success.
    * NULL: H0 = D (unchanged). */
   int (*metric_apply)(void *context, int class_index, double *field);
   void *metric_context;
};

struct visco_psv_exact_lbfgs_report {
   int action, pair, pairs_used;
   double curvature;     /* s.y/(|s||y|) of the candidate pair, else 0 */
   double gamma;         /* scaling of the initial metric */
   double descent;       /* D-cosine between G and the direction */
   double raw_descent;   /* sum raw gradient * sigma * d, must be > 0 */
   double kappa;         /* output scaling; 1/kappa is the natural step */
   double sigma[VISCO_PSV_EXACT_LBFGS_CLASSES];
   long blocked_entries; /* P-2b.3: entries removed from q and r */
   double kappa_class[VISCO_PSV_EXACT_LBFGS_CLASSES];  /* W4; 0 if unused */
};

int visco_psv_exact_lbfgs_begin_stage(MPI_Comm comm, int nx, int ny, int memory,
        float **base[VISCO_PSV_EXACT_LBFGS_CLASSES], float **mask);
/* As above; local != 0 selects the parameter scaling of OPT_STEP_SCALING = 3:
 * x = m / m_s per cell, m_s = base at the stage start (fixed in the stage),
 * instead of x = m / sigma_c. */
int visco_psv_exact_lbfgs_begin_stage_scaled(MPI_Comm comm, int nx, int ny,
        int memory, float **base[VISCO_PSV_EXACT_LBFGS_CLASSES], float **mask,
        int local);
int visco_psv_exact_lbfgs_step(
        const struct visco_psv_exact_lbfgs_request *request,
        struct visco_psv_exact_lbfgs_report *report);
void visco_psv_exact_lbfgs_free(void);

#endif
