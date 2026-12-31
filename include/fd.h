/*------------------------------------------------------------------------
 *  fd.h - header file for DENISE
 *
 *  Daniel Koehn
 *  Kiel, 24.07.2016
 *  ---------------------------------------------------------------------*/

/* files to include */
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include <time.h>
#include <mpi.h>

#define iround(x) ((int)(floor)(x+0.5))
#define min(x,y) ((x<y)?x:y)    
#define max(x,y) ((x<y)?y:x)
#define fsign(x) ((x<0.0)?(-1):1)    

#define PI (3.141592653589793)
#define NPAR 100
#define STRING_SIZE 74
#define STRING_SIZE2 256
#define REQUEST_COUNT 4

#define Q_PARAMETERIZATION_LEGACY 0
#define Q_PARAMETERIZATION_PHYSICAL 1

/* Precomputed fixed-FL least-squares map from physical target Q to 1/tau. */
struct q_tau_mapping {
   int mode;
   int sample_count;
   double inverse_tau_per_q;
   double inverse_tau_offset;
};

void init_q_tau_mapping(struct q_tau_mapping *mapping, int mode, int mechanisms,
                        const float *relaxation_frequencies_hz,
                        float fmin_hz, float fmax_hz, float df_hz);
float q_to_tau(float target_q, const struct q_tau_mapping *mapping);
double q_to_tau_derivative(float target_q,
                           const struct q_tau_mapping *mapping);

double visco_sh_harmonic_pair(double left, double right);
int visco_sh_harmonic_pair_vjp(double left, double right, double bar_value,
                               double *bar_left, double *bar_right);
void visco_sh_av_tau_local_vjp(double bar_tau_x, double bar_tau_y,
                               double bar_tau_cells[4]);
double visco_sh_rhoi_value(double rho);
double visco_sh_rhoi_vjp(double rho, double bar_rhoi);
double visco_sh_velocity_rhoi_vjp(double dt, double dh,
                                  double corrected_qx, double corrected_qy,
                                  double bar_v_next);
int visco_sh_material_patch_forward(
        int invmat1, const struct q_tau_mapping *mapping,
        const double primary[4], const double rho[4], const double q[4],
        double output[5]);
int visco_sh_material_patch_vjp(
        int invmat1, const struct q_tau_mapping *mapping,
        const double primary[4], const double rho[4], const double q[4],
        const double bar_output[5], double bar_primary[4],
        double bar_rho[4], double bar_q[4]);

/* C7b consumes cotangents at the outputs of the material-dependent velocity
 * and constitutive operations of one physical timestep.  It returns native
 * coefficient sensitivities only; no time accumulation or physical-model
 * parameter mapping is performed here. */
struct visco_sh_material_timestep_vjp_input {
   int mechanisms;
   double dt, dh;
   double qsum, strain_x, strain_y;
   double bar_v_post_velocity;
   double bar_sxz_next, bar_syz_next;
   const double *bar_r_next, *bar_q_next;
   double mu_x, tau_x, mu_y, tau_y;
   double reference_sum;
   const double *eta_x, *b_x, *eta_y, *b_y;
   double forward_f_x, forward_f_y;
   const double *forward_a_x, *forward_c_x;
   const double *forward_a_y, *forward_c_y;
};

struct visco_sh_material_timestep_vjp_output {
   double g_rhoi;
   double g_mu_x, g_mu_y;
   double g_tau_x, g_tau_y;
};

int visco_sh_material_timestep_vjp(
        const struct visco_sh_material_timestep_vjp_input *input,
        struct visco_sh_material_timestep_vjp_output *output);

/* Exact reduction for the verified discrete objective at DTINV == 1.
 * Operator-level dt factors already belong to the supplied C7b per-step
 * VJPs; the objective is an unweighted sample sum, so this helper adds no
 * temporal scale.  DTINV > 1 has no verified end-to-end contract yet. */
int visco_sh_temporal_native_gradient_accumulate(
        int timesteps, int points, int dtinv,
        const struct visco_sh_material_timestep_vjp_output *series,
        struct visco_sh_material_timestep_vjp_output *accumulated);

struct visco_sh_native_material_gradient_fields {
   double **g_rhoi;
   double **g_mu_x, **g_mu_y;
   double **g_tau_x, **g_tau_y;
};

/* Exact transpose of the locked distributed C6 material graph.  primary_post
 * and rho_post are the post-matcopy fields; owned_q is differentiated only
 * after H^T then V^T has returned tau cotangents to owned cells. */
int visco_sh_distributed_material_gradient_vjp(
        int invmat1, const struct q_tau_mapping *mapping,
        float **primary_post, float **rho_post, float **owned_q,
        const struct visco_sh_native_material_gradient_fields *native,
        float **grad_primary, float **grad_rho, float **grad_q);

/* ---------------------------------- */
/* declaration of PSV data-structures */
/* ---------------------------------- */

/* PSV (visco)-elastic wavefield variables */
struct wavePSV{
   float  ** pvx, ** pvy, **  pvxp1, **  pvyp1, **  pvxm1, **  pvym1;
   float  ** psxx, **  psxy, **  psyy, ** ux, ** uy, ** uxy, ** uyx, ** uttx, ** utty;
   float *** pr, ***pp, ***pq;
} wavePSV; 

/* PSV PML variables*/
struct wavePSV_PML{
   float * d_x, * K_x, * alpha_prime_x, * a_x, * b_x, * d_x_half, * K_x_half, * alpha_prime_x_half; 
   float * a_x_half, * b_x_half, * d_y, * K_y, * alpha_prime_y, * a_y, * b_y, * d_y_half, * K_y_half; 
   float * alpha_prime_y_half, * a_y_half, * b_y_half, ** psi_sxx_x, ** psi_syy_y, ** psi_sxy_y; 
   float ** psi_sxy_x, ** psi_vxx, ** psi_vyy, ** psi_vxy, ** psi_vyx, ** psi_vxxs;
   float  **  absorb_coeff;
} wavePSV_PML;

/* Opaque, independently owned restart state for the frozen one-rank exact
 * viscoelastic P/SV forward configuration. */
struct visco_psv_checkpoint;

/* PSV material parameters */
struct matPSV{
   float  **prho, **prip, **prjp, **ppi, **pu, **puipjp;
   /* Physical Qp/Qs are authoritative for exact viscoelastic FWI. */
   float **pqp, **pqs, **ptaus, **ptaup, *etaip, *etajm, *peta, **ptausipjp, **fipjp, ***dip, *bip, *bjm;
   float *cip, *cjm, ***d, ***e, **f, **g;
} matPSV;

/* PSV FWI variables */
struct fwiPSV{
   float  **  prho_old, **pu_old, **ppi_old;
   float  ** Vp0, ** Vs0, ** Rho0;
   float  **waveconv, **waveconv_lam, **waveconv_mu, **waveconv_rho, **waveconv_rho_s, **waveconv_u;
   float **waveconv_shot, **waveconv_u_shot, **waveconv_rho_shot;
   /* Native staggered-grid correlations for the exact elastic PSV VJP. */
   float **waveconv_lam_exact, **waveconv_mu_normal_exact, **waveconv_mu_xy_exact;
   float **waveconv_rho_x_exact, **waveconv_rho_y_exact;
   float **waveconv_qp_exact, **waveconv_qs_exact;
   float ** gradg, ** gradp,** gradg_rho, ** gradp_rho, ** gradg_u, ** gradp_u;
   float  *forward_prop_x, *forward_prop_y, *forward_prop_rho_x, *forward_prop_u, *forward_prop_rho_y;
   /* allocated length of each forward_prop_* vector (alloc_fwiPSV) */
   size_t forward_prop_length;
} fwiPSV;

/* PSV seismogram variables */
struct seisPSV{
   float ** sectionvx, ** sectionvy, ** sectionp, ** sectioncurl, ** sectiondiv;
   float ** fulldata, ** fulldata_vx, ** fulldata_vy;
   float ** fulldata_p, ** fulldata_curl,  ** fulldata_div;
} seisPSV;

/* PSV seismogram variables for FWI */
struct seisPSVfwi{
   float ** sectionvxdata, ** sectionvxdiff, ** sectionvxdiffold, ** sectionvydiffold;
   float ** sectionvydiff, ** sectionvydata, ** sectionread;
   float ** sectionpdata, ** sectionpdiff, ** sectionpdiffold;
   float energy;
   double L2;
} seisPSVfwi;

/* Acquisition geometry */
struct acq{
   int * recswitch, ** recpos, ** recpos_loc;
   float ** srcpos, **srcpos_loc, ** srcpos1;
   float ** srcpos_loc_back, ** signals;
} acq;

/* PSV MPI variables */
struct mpiPSV{
   float ** bufferlef_to_rig,  ** bufferrig_to_lef, ** buffertop_to_bot, ** bufferbot_to_top;
} mpiPSV;

struct visco_psv_exact_fwi_request {
   struct wavePSV *wave;
   struct wavePSV_PML *pml;
   struct matPSV *material;
   struct fwiPSV *fwi;
   struct mpiPSV *mpi;
   struct seisPSV *seis;
   struct seisPSVfwi *data;
   struct acq *acquisition;
   float *hc;
   float **Ws, **Wr;
   int iter, stage, shot, nsrc, ns, ntr, ntr_glob, nsrc_glob, nsrc_loc;
   int hin;
   int *DTINV_help;
   MPI_Request *req_send, *req_rec;
   double base_objective;
};

/* ---------------------------------- */
/* declaration of VTI data-structures */
/* ---------------------------------- */

/* VTI material parameters */
struct matVTI{
   float  **prho, **prip, **prjp, **c11, **c13, **c33, **c44, **c44h;
} matVTI;

/* ---------------------------------- */
/* declaration of TTI data-structures */
/* ---------------------------------- */

/* TTI material parameters */
struct matTTI{
   float  **prho, **prip, **prjp, **c11, **c13, **c33, **c44, **d11, **d13, **d15, **d33, **d35, **d55, **d15h, **d35h, **d55h, **theta;
} matTTI;

/* ---------------------------------- */
/* declaration of AC data-structures */
/* ---------------------------------- */

/* AC material parameters */
struct matAC{
   float  **prho, **prip, **prjp, **ppi;
   float **ptaus, **ptaup, *etaip, *etajm, *peta, **ptausipjp, **fipjp, ***dip, *bip, *bjm;
   float *cip, *cjm, ***d, ***e, **f, **g;
} matAC;

/* AC (visco)-acoustic wavefield variables */
struct waveAC{
   float  ** pvx, ** pvy, **  pvxp1, **  pvyp1, **  pvxm1, **  pvym1;
   float  ** p, ** ux, ** uy, ** uxy, ** uyx, ** uttx, ** utty;
   float *** pr, ***pp, ***pq;
} waveAC; 

/* AC PML variables*/
struct waveAC_PML{
   float * d_x, * K_x, * alpha_prime_x, * a_x, * b_x, * d_x_half, * K_x_half, * alpha_prime_x_half; 
   float * a_x_half, * b_x_half, * d_y, * K_y, * alpha_prime_y, * a_y, * b_y, * d_y_half, * K_y_half; 
   float * alpha_prime_y_half, * a_y_half, * b_y_half, ** psi_p_x, ** psi_p_y; 
   float ** psi_vxx, ** psi_vyy, ** psi_vxxs;
   float  **  absorb_coeff;
} waveAC_PML;

/* ---------------------------------- */
/* declaration of SH data-structures */
/* ---------------------------------- */

/* SH FWI variables */
struct fwiSH{
   float  **  prho_old, **pu_old, **ptaus_old;
   float  ** Vs0, ** Rho0, ** Taus0;
   float  ** waveconv_mu, **waveconv_rho, **waveconv_ts, **waveconv_rho_s, **waveconv_u,  **waveconv_ts_s;
   float  ** waveconv_u_shot, **waveconv_rho_shot, **waveconv_ts_shot;
   float  ** waveconv_u_x_shot, **waveconv_u_y_shot;
   float  ** gradg_rho, ** gradp_rho, ** gradg_u, ** gradp_u, ** gradg_ts, ** gradp_ts;
   float   * forward_prop_z, *forward_prop_rho_z, *forward_prop_sxz, *forward_prop_syz;
   float  ** forward_prop_rxz, **forward_prop_ryz, ***Rxz, ***Ryz, ***rxzt, ***ryzt;
   float  ** c1mu, ** c4mu, ** c1ts, ** c4ts, * tausl;
   float  ** hess_rho2, ** hess_mu2, ** hess_ts2, **hess_vs2, **hess_rho2p;
   float  ** hess_muts, ** hess_murho, ** hess_tsrho; 
} fwiSH;

/* SH material parameters */
struct matSH{
   float  **prho, **prhoi, **puip, **pujp, **pu, **puipjp;
   float **pqs, **ptaus, *etaip, *etajm, *peta, **ptausipjp, **fipjp, ***dip, *bip, *bjm;
   float *cip, *cjm, ***d, ***e, **f, **g;
} matSH;

/* SH seismogram variables */
struct seisSH{
   float ** sectionvz;
   float ** fulldata_vz;
} seisSH;

/* SH seismogram variables for FWI */
struct seisSHfwi{
   float ** sectionvzdata, ** sectionvzdiff, ** sectionvzdiffold;
   float ** sectionread;
   float energy;
   double L2;
} seisSHfwi;

/* SH (visco)-elastic wavefield variables */
struct waveSH{
   float  ** pvz, **  pvzp1, **  pvzm1, ** psxz, ** psyz;
   float  ** uz, ** uxz, ** uzx, ** uttz;
   float *** pr, ***pp, ***pq;
} waveSH; 

/* SH PML variables*/
struct waveSH_PML{
   float * d_x, * K_x, * alpha_prime_x, * a_x, * b_x, * d_x_half, * K_x_half, * alpha_prime_x_half; 
   float * a_x_half, * b_x_half, * d_y, * K_y, * alpha_prime_y, * a_y, * b_y, * d_y_half, * K_y_half; 
   float * alpha_prime_y_half, * a_y_half, * b_y_half, ** psi_p_x, ** psi_p_y; 
   float ** psi_syz_y, ** psi_sxz_x, ** psi_vzy, ** psi_vzx;
   float  **  absorb_coeff;
} waveSH_PML;

/* Propagating state and fixed coefficients for one exact viscoelastic SH
 * full-state transpose step.  Input and output cotangent states must be
 * distinct.  Rows/columns include the allocated SH halo range; CPML fields
 * use their native NY x 2*FW / 2*FW x NX layouts. */
struct visco_sh_full_state {
   float **vz, **sxz, **syz;
   float ***r, ***q;
   float **psi_sxz_x, **psi_syz_y;
   float **psi_vzx, **psi_vzy;
};

struct visco_sh_full_step_config {
   int nx, ny, fdorder, mechanisms, fw, free_surface, boundary;
   int pos[3], nproc_x, nproc_y, index[5];
   float dt, dh;
   const float *hc;
   float **rhoi, **fipjp, **f;
   const float *bip, *bjm, *cip, *cjm;
   float ***dip, ***d;
   const float *K_x, *a_x, *b_x;
   const float *K_x_half, *a_x_half, *b_x_half;
   const float *K_y, *a_y, *b_y;
   const float *K_y_half, *a_y_half, *b_y_half;
   int nrec;
   const int *rec_x, *rec_y;
   const double *bar_receiver;
   int nsrc;
   const int *src_x, *src_y, *source_type;
   MPI_Comm comm;
};

/* Minimal forward observables required by the exact viscoelastic SH material
 * VJPs.  Each channel is defined only on the owned 1..ny, 1..nx domain. */
struct visco_sh_material_observable_step {
   float **qsum;
   float **strain_x;
   float **strain_y;
};

/* Optional passive material-gradient capture for one full-state adjoint step.
 * Material and observable inputs are read-only.  native_output is overwritten
 * on owned cells only; no temporal accumulation or physical-model mapping is
 * performed by this interface. */
struct visco_sh_reverse_material_plan;
struct visco_sh_material_adjoint_step_context {
   const struct visco_sh_material_observable_step *observable;
   float **mu_x, **tau_x;
   float **mu_y, **tau_y;
   double reference_sum;
   const float *eta_x, *eta_y;
   struct visco_sh_native_material_gradient_fields *native_output;
   /* K-7, optional (zero keeps the behaviour above): plan holds the
    * time-invariant GSLS derivatives of every cell for exactly these
    * material inputs; accumulate adds the step output to native_output
    * instead of overwriting it. */
   const struct visco_sh_reverse_material_plan *plan;
   int accumulate;
};

int visco_sh_reverse_material_plan_create(
        const struct visco_sh_full_step_config *cfg,
        const struct visco_sh_material_adjoint_step_context *material,
        struct visco_sh_reverse_material_plan **plan);
void visco_sh_reverse_material_plan_free(
        struct visco_sh_reverse_material_plan *plan);
const double *visco_sh_reverse_material_plan_coefficients(
        const struct visco_sh_reverse_material_plan *plan, int *stride);

/* Physical-timestep-major storage.  C7 initially requires dtinv == 1. */
struct visco_sh_material_observable_trajectory {
   int nx, ny, nsteps, dtinv;
   struct visco_sh_material_observable_step *steps;
};

/* C7c-b2 material inputs and owned physical-gradient outputs for the
 * reverse-time companion driver.  All inputs are borrowed and read-only;
 * gradient outputs are overwritten only after complete preflight. */
struct visco_sh_reverse_time_material_context {
   const struct visco_sh_material_observable_trajectory *trajectory;
   float **mu_x, **tau_x;
   float **mu_y, **tau_y;
   double reference_sum;
   const float *eta_x, *eta_y;
   int invmat1;
   const struct q_tau_mapping *mapping;
   float **primary_post, **rho_post, **owned_q;
   float **grad_primary, **grad_rho, **grad_q;
};

/* Stage constants used only by exact SH LNORM 8/16. */
struct visco_sh_agc {
   int half_samples;
   double floor_rel;
};

/* SH-FENSTER-01 (docs/sh_fenster_01_contract.md): the windows of the current
 * stage from the table of record 208.  The data weights of all windows of a
 * shot are one block: window w (0-based) starts at w*nrec_local*ns. */
struct visco_sh_exact_window_set {
   int count;               /* number of windows of the stage */
   const double *factor;    /* [count], weight of the window in J, >= 0 */
   double *trace;           /* output, [count*nrec_local][3]: observed energy
                             * in the window (0/1), correlation, |b|^2 */
};

/* Inactive C8c objective-only bridge for one prepared production shot. */
struct visco_sh_exact_objective_shot_request {
   struct waveSH *wave;
   struct waveSH_PML *pml;
   struct matSH *material;
   struct fwiSH *fwi;
   struct mpiPSV *mpi;
   struct seisSH *seismogram;
   struct seisSHfwi *legacy_fwi_seismogram;
   struct acq *acquisition;

   float *hc;

   int ishot;
   int nshots;
   int nsrc_local;
   int ns;
   int nrec_local;
   int hin;

   int *dtinv_help;

   float **source_energy;
   float **receiver_energy;

   MPI_Request *request_send;
   MPI_Request *request_receive;

   float **observed_vz;
   /* SH-S2: diagonal data weights w[(i-1)*ns+(k-1)] of the time window and
    * offset mask, or NULL (unweighted, the pre-S2 code path).  Required
    * non-NULL exactly when TIME_FILT == 1, TIMEWIN != 0 or OFFSET_MUTE != 0. */
   const double *data_weight;
   /* SH-S4, read only with LNORM == 5: normalized cross-correlation per
    * trace (0) or per shot (1) with the effective relative floor (> 0). */
   int ncc_scope;
   double ncc_floor;
   struct visco_sh_agc agc;
   /* SH-FENSTER-01: NULL, or the windows of the stage; data_weight then holds
    * the block of all windows. */
   const struct visco_sh_exact_window_set *windows;
};

struct visco_sh_exact_objective_shot_result {
   double objective;
};

/* Inactive C8b2-b1 bridge for one already prepared production shot.  The
 * observed traces use the native DENISE [receiver][1..ns] layout.  Gradient
 * outputs are raw owned-cell objective derivatives and are overwritten only
 * after complete preflight. */
struct visco_sh_exact_shot_request {
   struct waveSH *wave;
   struct waveSH_PML *pml;
   struct matSH *material;
   struct fwiSH *fwi;
   struct mpiPSV *mpi;
   struct seisSH *seismogram;
   struct seisSHfwi *legacy_fwi_seismogram;
   struct acq *acquisition;
   float *hc;
   int ishot, nshots, nsrc_local, ns, nrec_local, hin;
   int *dtinv_help;
   float **source_energy, **receiver_energy;
   MPI_Request *request_send, *request_receive;
   float **observed_vz;
   double *receiver_cotangent;
   float **grad_primary, **grad_rho, **grad_q;
   const double *data_weight;   /* SH-S2, as in the objective shot request */
   int ncc_scope;               /* SH-S4, as in the objective shot request */
   double ncc_floor;
   struct visco_sh_agc agc;
   const struct visco_sh_exact_window_set *windows;   /* SH-FENSTER-01, likewise */
};

struct visco_sh_exact_shot_result {
   double objective;
};

/* Inactive C8b2-b2 acquisition/shot wrapper around the locked exact-shot
 * bridge.  For RUN_MULTIPLE_SHOTS != 0, every source column is one shot;
 * otherwise all source columns form one simultaneous-source experiment.
 * Objective and raw owned-cell physical gradients always use this identical
 * shot set.  Input workspaces/acquisition are borrowed; outputs are
 * overwritten after complete preflight. */
struct visco_sh_exact_multi_shot_request {
   struct visco_sh_agc agc;
   struct waveSH *wave;
   struct waveSH_PML *pml;
   struct matSH *material;
   struct fwiSH *fwi;
   struct mpiPSV *mpi;
   struct seisSH *seismogram;
   struct seisSHfwi *legacy_fwi_seismogram;
   struct acq *acquisition;
   float *hc;
   int iter, nsrc, ns, nrec_local, nrec_global, hin;
   int *dtinv_help;
   float **source_energy, **receiver_energy;
   MPI_Request *request_send, *request_receive;
   float **grad_primary, **grad_rho, **grad_q;
};

struct visco_sh_exact_multi_shot_result {
   double objective;
   int shot_count;
};

/* Inactive C8c non-owning optimizer boundary.  Raw inputs are objective
 * derivatives, including physical Q.  Outputs hold the subtractive step p
 * for m_trial = m_base - alpha * p; this baseline adapter uses p = g_raw,
 * so the mathematical trajectory direction is -p. */
struct visco_sh_exact_optimizer_boundary {
   int nx, ny;

   float **grad_raw_primary;
   float **grad_raw_rho;
   float **grad_raw_q;

   float **optimizer_step_primary;
   float **optimizer_step_rho;
   float **optimizer_step_q;
};

/* Inactive C8c non-owning trial-state boundary.  Physical Q is the optimized
 * parameter; tau is derived solver state only. */
struct visco_sh_exact_trial_state_request {
   int nx, ny;

   float alpha;

   int primary_bounds_enabled;
   float primary_lower, primary_upper;
   float rho_lower, rho_upper;
   float q_lower, q_upper;

   const struct q_tau_mapping *q_mapping;

   float **base_primary;
   float **base_rho;
   float **base_q;

   float **optimizer_step_primary;
   float **optimizer_step_rho;
   float **optimizer_step_q;

   float **trial_primary;
   float **trial_rho;
   float **trial_q;
   float **trial_tau;
};

/* Inactive collective B4B composition boundary for exact viscoelastic SH
 * trial objectives. Base parameter storage is borrowed and immutable. The
 * embedded B2 request owns the subtractive convention
 * m_trial = m_base - alpha * p and physical Q remains authoritative. Trial
 * parameter buffers and trial_material must be preallocated, mutually
 * separate from Base storage, and reusable; objective.material must name that
 * same trial_material target. All ranks in MPI_COMM_WORLD call collectively
 * with matching configuration. B3B consequently supports independent shots
 * and the one-source simultaneous experiment, while its Contract-C rejection
 * remains authoritative for simultaneous multi-source observations. The
 * result is published only after B2, B4A, and B3B all succeed. */
struct visco_sh_exact_trial_objective_request {
   struct visco_sh_exact_trial_state_request trial_state;
   struct matSH *trial_material;
   int mechanisms;
   float dt;
   const float *frequencies_hz, *peta;
   struct visco_sh_exact_multi_shot_request objective;
   /* SH-SCHRANKEN-01: optional projection of the trial parameters, applied
    * after the trial state is built and before the material; local, 0 on
    * success. NULL: the trial state is used as built (unchanged). */
   int (*project_trial)(void *context,
           const struct visco_sh_exact_trial_state_request *trial);
   void *project_context;
};

struct visco_sh_exact_trial_objective_result {
   double objective;
};

/* Inactive collective B5A exact physical-Q line-search boundary.  The
 * embedded B4B request is borrowed as a reusable Trial evaluator; B5A changes
 * only the alpha in a local request copy.  Base storage remains immutable and
 * the selected Trial is not committed.  All ranks must supply identical
 * scalar policy inputs and enter collectively. */
struct visco_sh_exact_line_search_request {
   struct visco_sh_exact_trial_objective_request trial_objective;
   double base_objective;
   float initial_alpha;
   float scale_factor;
   int max_retries;
};

struct visco_sh_exact_line_search_result {
   float selected_alpha;
   double selected_objective;
   int candidate_count;
   int bracketed;
};

int visco_sh_material_observable_trajectory_init(
        struct visco_sh_material_observable_trajectory *trajectory,
        int nx, int ny, int nsteps, int dtinv, int fw, int free_surface,
        int boundary, int nproc_x, int nproc_y);
void visco_sh_material_observable_trajectory_release(
        struct visco_sh_material_observable_trajectory *trajectory);
int visco_sh_material_observable_begin_step(
        struct visco_sh_material_observable_trajectory *trajectory, int step);
void visco_sh_material_observable_end_step(void);
/* K-5 segmented storage with checkpoint/replay
 * (docs/sh_k5_checkpoint_replay_contract.md) */
size_t visco_sh_material_observable_replay_floats(int nx, int ny, int fdorder,
                                                  int fw, int l);
int visco_sh_material_observable_segments(int requested, int nx, int ny, int nsteps,
                                          size_t checkpoint_floats);
double visco_sh_material_observable_history_bytes(int nx, int ny, int nsteps,
                                                  int segments, size_t checkpoint_floats);
void visco_sh_material_observable_request_segments(int segments,
                                                   size_t checkpoint_floats);
/* K-5 wrappers on the parameter globals (sh_visc.c) */
size_t sh_visc_replay_floats(void);
int sh_visc_exact_segments(int requested);
double sh_visc_exact_history_bytes(int segments);
void sh_visc_use_exact_segments(int segments);
int visco_sh_material_observable_is_segmented(
        const struct visco_sh_material_observable_trajectory *trajectory);
int visco_sh_material_observable_set_replay(
        struct visco_sh_material_observable_trajectory *trajectory,
        void (*save)(void *context, float *payload),
        void (*restore)(void *context, const float *payload),
        void (*run)(void *context, int first_step, int last_step),
        void *context, size_t checkpoint_floats);
int visco_sh_material_observable_forward_boundary(
        struct visco_sh_material_observable_trajectory *trajectory, int step);
int visco_sh_material_observable_load_step(
        const struct visco_sh_material_observable_trajectory *trajectory,
        int step);
#if defined(__GNUC__)
int visco_sh_material_observable_is_active(void) __attribute__((weak));
void visco_sh_material_observable_capture_qsum(
        int j, int i, float qsum) __attribute__((weak));
void visco_sh_material_observable_capture_strain(
        int j, int i, float strain_x, float strain_y) __attribute__((weak));
#else
int visco_sh_material_observable_is_active(void);
void visco_sh_material_observable_capture_qsum(int j, int i, float qsum);
void visco_sh_material_observable_capture_strain(
        int j, int i, float strain_x, float strain_y);
#endif
#if defined(M63C_MATERIAL_OBSERVABLE_TEST_COUNTERS)
void visco_sh_material_observable_test_reset_counts(void);
size_t visco_sh_material_observable_test_qsum_count(void);
size_t visco_sh_material_observable_test_strain_count(void);
#endif

/* ------------- */
/* PSV functions */
/* ------------- */

void alloc_fwiPSV(struct fwiPSV *fwiPSV);

void alloc_matPSV(struct matPSV *matPSV);

void alloc_mpiPSV(struct mpiPSV *mpiPSV);

void alloc_seisPSV(int ntr, int ns, struct seisPSV *seisPSV);

void alloc_seisPSVfull(struct seisPSV *seisPSV, int ntr_glob);

void alloc_seisPSVfwi(int ntr, int ntr_glob, int ns, struct seisPSVfwi *seisPSVfwi);

void alloc_PSV(struct wavePSV *wavePSV, struct wavePSV_PML *wavePSV_PML);

void ass_gradPSV(struct fwiPSV *fwiPSV, struct matPSV *matPSV, int iter);

void assemble_gradPSV_exact(struct fwiPSV *fwiPSV, struct matPSV *matPSV,
                            struct mpiPSV *mpiPSV, int iter,
                            MPI_Request *req_send, MPI_Request *req_rec);

int visco_psv_exact_supported(void);
int visco_psv_exact_free_surface(void);
/* PSV-P-5 record 184: flat fluid/solid contact (psv_fluid_contact.c). */
void psv_fluid_contact_begin(void);
int psv_fluid_contact_cell(int i, int j, float vp, float vs, float rho,
                           float qp, float qs);
void psv_fluid_contact_end(void);
int psv_fluid_contact_seafloor_row(void);
int psv_fluid_contact_fluid_row(int gj);
void psv_fluid_contact_check_receivers(int **recpos, int ntr);

/* P6-C1-VORWAERTS-01 (records 202-207): forward run over smooth topography. */
void psv_topo_c1_check_config(void);
/* P6-C1-OBERFLAECHE-01: y of a source or receiver from the y column of its file (record 207). */
double psv_topo_c1_file_y(double x, double y);
float psv_topo_c1_source_y(double x, double y);
void psv_topo_c1(struct matPSV *matPSV, struct seisPSV *seisPSV, struct acq *acq, int ishot, int nsrc, int ntr);
/* P6-C1-GRADIENT-01: the same operator in the exact FWI loop (psv_topo_c1_fwi.c). */
int psv_topo_c1_fwi_active(void);
void psv_topo_c1_fwi_check_stage(int stage, struct acq *acq, int nsrc, int ntr);
void psv_topo_c1_fwi_begin(struct matPSV *matPSV, struct acq *acq, int nsrc);
int psv_topo_c1_fixed_cell(int j, int i);
int psv_topo_c1_trial_valid(struct matPSV *matPSV);
double psv_topo_c1_fwi_objective(struct matPSV *matPSV, struct acq *acq, int iter, int nsrc, int ntr);
double psv_topo_c1_fwi_gradient(struct matPSV *matPSV, struct fwiPSV *fwiPSV, struct acq *acq, int iter, int nsrc, int ntr);
/* P6-C1-DATENWEG-01: filter, window, mutes and component of a stage (psv_topo_c1_select.c). */
void psv_topo_c1_select_report(int stage);
float visco_psv_exact_surface_weight(int r);
float visco_psv_exact_surface_sum(const float *hc);
float visco_psv_exact_surface_ey(float ex, float q_old, float f, float g,
                                 float d, float e, float b, float c);
void visco_psv_exact_surface_ghosts(float **vx, float **vy, float ***q,
        float **f, float **g, float ***d, float ***e, float *bjm, float *cjm,
        float **psi_vxx, float **psi_vyx, float *K_x, float *a_x, float *b_x,
        float *K_x_half, float *a_x_half, float *b_x_half, float *hc);
void visco_psv_exact_surface_stress(float **syy, float **sxy);
void visco_psv_exact_surface_check_sources(float **srcpos_loc, int nsrc_loc);
void visco_psv_exact_surface_grid_check(float **vs);
int visco_psv_exact_data_selection_active(void);
void visco_psv_exact_read_picks(int ishot, int ntr_glob, double *picks);
double visco_psv_exact_sample_weight(int k, int ns, double p);
void visco_psv_exact_selected_residual(struct seisPSV *seis,
        struct seisPSVfwi *fwi, int **recpos, int **recpos_loc, int ntr_glob,
        int ntr, int nsrc_glob, float **srcpos, int ishot, int ns, int iter,
        int swstestshot);
void visco_psv_exact_data_selection_check(void);
void visco_psv_exact_selection_operator(struct seisPSVfwi *fwi, int **recpos,
        int ntr_glob, int nsrc_glob, float **srcpos, int ishot, int ns,
        int iter, float *bd, double *w);
/* PSV-P-3c source estimation (src/PSV/visco_psv_exact_stf.c). */
int visco_psv_exact_stf_active(void);
void visco_psv_exact_stf_stage_begin(int stage, int nshots, float **srcpos);
double visco_psv_exact_stf_prepare_shot(struct wavePSV *wave, struct wavePSV_PML *pml,
        struct matPSV *mat, struct fwiPSV *fwi, struct mpiPSV *mpi,
        struct seisPSV *seis, struct seisPSVfwi *seisfwi, struct acq *acq,
        float *hc, int ishot, int nshots, int nsrc_loc, int ns, int ntr,
        int ntr_glob, int nsrc_glob, float **Ws, float **Wr, int hin,
        int *DTINV_help, int iter, MPI_Request *req_send, MPI_Request *req_rec);
void visco_psv_exact_stf_check_forward(int ishot, double d_forward);
void visco_psv_exact_stf_write(const char *prefix, int stage, int iteration);
void visco_psv_exact_data_selection_stage(int stage, int **recpos, int ntr_glob,
                                          float **srcpos, int nsrc_glob, int readrec);
void visco_psv_surface_log(int exact);
int visco_psv_exact_enabled(void);
void visco_psv_exact_begin(void);
void visco_psv_exact_forward_boundary(struct wavePSV *wave,
                                      struct wavePSV_PML *pml,
                                      int timestep);
void visco_psv_exact_finish(
        const struct visco_psv_exact_fwi_request *request);
void exchange_s_adjoint_PSV(double *asxx, double *asyy, double *asxy,
                            int pitch);
void exchange_v_adjoint_PSV(double *avx, double *avy, int pitch);
struct visco_psv_checkpoint *visco_psv_checkpoint_create(void);
void visco_psv_checkpoint_capture(struct visco_psv_checkpoint *checkpoint,
                                  const struct wavePSV *wave,
                                  const struct wavePSV_PML *pml,
                                  int timestep);
void visco_psv_checkpoint_restore(const struct visco_psv_checkpoint *checkpoint,
                                  struct wavePSV *wave,
                                  struct wavePSV_PML *pml);
void visco_psv_checkpoint_destroy(struct visco_psv_checkpoint *checkpoint);
size_t visco_psv_checkpoint_payload_bytes(
        const struct visco_psv_checkpoint *checkpoint);
int visco_psv_checkpoint_timestep(
        const struct visco_psv_checkpoint *checkpoint);
int visco_psv_checkpoint_matches_live(
        const struct visco_psv_checkpoint *checkpoint,
        const struct wavePSV *wave, const struct wavePSV_PML *pml,
        unsigned int *field_mismatch_mask);
int visco_psv_checkpoint_equal(
        const struct visco_psv_checkpoint *left,
        const struct visco_psv_checkpoint *right,
        unsigned int *field_mismatch_mask);
void visco_psv_exact_replay_begin(int first_timestep);
void visco_psv_exact_replay_end(size_t compared[6], size_t mismatches[6]);
double visco_psv_exact_active_step(
        const struct visco_psv_exact_fwi_request *request);
/* PSV-P-2b: start-model check of the vp/vs condition (OPT_BOUNDS = 1). */
void visco_psv_exact_check_start_model(float **vp, float **vs);
/* PSV-P-2 search direction (docs/psv_p2_search_direction.md). */
struct visco_psv_exact_direction_report {
   double gp;              /* sum raw gradient * direction, must be > 0 */
   double field_max[5];    /* masked maximum of the scaled field per class */
   double model_max[5];    /* masked maximum of the base model per class */
   int lbfgs;              /* 1: the L-BFGS fields below are set */
   int lbfgs_action, lbfgs_pair, lbfgs_pairs_used;
   double lbfgs_curvature, lbfgs_gamma, lbfgs_descent, lbfgs_raw_descent;
   double lbfgs_kappa;
   /* P-2b.3 (OPT_BOUNDS = 1): fallbacks so far, entries removed from q, r */
   int lbfgs_restarts;
   long lbfgs_blocked_entries;
   /* P-2b diagnostics (OPT_BOUNDS = 1 and OPT_DIAG_OUT = 1), class 0 vp, 1 vs; side 0 lower,
    * 1 upper.  first_blocked: smallest global cell index (gj-1)*NXG+gi-1 of
    * a blocked cell, -1 if none.  residence: longest run of consecutive
    * iterations a cell of the class has been at a bound in this stage. */
   int diagnostics;
   long at_bound[2][2], blocked[2][2], first_blocked[2][2];
   int max_residence[2];
   /* PSV-P-2c: non-zero if the builder ended the stage (record 137 = 1);
    * states and subcases of include/visco_psv_exact_linesearch.h */
   int stop_state, stop_subcase;
   /* PSV-OPT-WERKZEUGE-01 W4 (OPT_STEP_SCALING = 4): per-class step limit
    * max|u_c| / modelmax_c of the steepest-descent field before scaling
    * (class 0 vp, 1 vs), and the per-class output scaling of L-BFGS. */
   double class_ratio[2];
   double lbfgs_kappa_class[2];
};
/* PSV-P-2c (docs/psv_p2c.md): named stage ends. */
int visco_psv_exact_p2c_active(void);
void visco_psv_exact_stage_end_line(int stage, int iter, int state, int subcase);
int visco_psv_exact_stage_ended(void);
/* PSV-PRO-01 (docs/psv_p2c.md 3a): the stage ended by the PRO rule. */
int visco_psv_exact_stage_converged(void);
void visco_psv_exact_stage_summary(int stagemax);
int visco_psv_exact_direction_enabled(void);
/* P-2b diagnostics: squared norm of the executed vp/vs step and its shares
 * within SRTRADIUS of a source and of a receiver (global, all ranks). */
void visco_psv_exact_direction_update_share(float ***base,
        const struct matPSV *material,
        const struct visco_psv_exact_fwi_request *request, double share[3]);
void visco_psv_exact_direction_check_config(void);
void visco_psv_exact_direction_build(float ***gradient, float ***base,
        const int *active, float ***direction,
        const struct visco_psv_exact_fwi_request *request,
        struct visco_psv_exact_direction_report *report);
void visco_psv_exact_direction_begin_gradient(void);
int visco_psv_exact_direction_energy_selected(void);
void visco_psv_exact_direction_energy_step(float **vx, float **vy);
void visco_psv_exact_direction_energy_add(const double *energy);
void visco_psv_exact_direction_add_shot(const struct acq *acq, int shot,
        int field, const double *data, size_t pitch, size_t offset);

float calc_mat_change_test_PSV(float  **  waveconv, float  **  waveconv_rho, float  **  waveconv_u, float  **  rho, float  **  rhonp1, float **  pi, float **  pinp1, float **  u, float **  unp1, 
int iter, int epstest, float eps_scale, int itest);

void calc_res_PSV(struct seisPSV *seisPSV, struct seisPSVfwi *seisPSVfwi, int *recswitch, int  **recpos, int  **recpos_loc, int ntr_glob,  int ntr, int nsrc_glob, float ** srcpos, int ishot, int ns, int iter,
                  int swstestshot);

void dealloc_PSV(struct wavePSV *wavePSV, struct wavePSV_PML *wavePSV_PML);

void exchange_s_PSV(float ** sxx, float ** syy, 
float ** sxy, float ** bufferlef_to_rig, float ** bufferrig_to_lef, 
float ** buffertop_to_bot, float ** bufferbot_to_top,
MPI_Request * req_send, MPI_Request * req_rec);

void exchange_v_PSV(float ** vx, float ** vy,  
float ** bufferlef_to_rig, float ** bufferrig_to_lef, 
float ** buffertop_to_bot, float ** bufferbot_to_top,
MPI_Request * req_send, MPI_Request * req_rec);

void extract_LBFGS_PSV( int iter, float ** waveconv, float ** gradp, float ** waveconv_u, float ** gradp_u, float ** waveconv_rho, float ** gradp_rho, float **ppi, float ** pu, float ** prho, float * r_LBFGS);

void extract_PCG_PSV(float * PCG_old, float ** waveconv, float ** waveconv_u, float ** waveconv_rho);

void FD_PSV();

void FWI_PSV();

double grad_obj_psv(struct wavePSV *wavePSV, struct wavePSV_PML *wavePSV_PML, struct matPSV *matPSV, struct fwiPSV *fwiPSV, struct mpiPSV *mpiPSV, 
         struct seisPSV *seisPSV, struct seisPSVfwi *seisPSVfwi, struct acq *acq, float *hc, int iter, int nsrc, int ns, int ntr, int ntr_glob, int nsrc_glob, 
         int nsrc_loc, int ntr_loc, int nstage, float **We, float **Ws, float **Wr, float ** taper_coeff, int hin, int *DTINV_help, 
         MPI_Request * req_send, MPI_Request * req_rec);

void matcopy_PSV(float ** prho, float ** ppi, float ** pu, float ** ptaup,
float ** ptaus);

void matcopy_elastic_PSV(float ** prho, float ** ppi, float ** pu);

void mem_fwiPSV(int nseismograms,int ntr, int ns, int fdo3, int nd, float buffsize, int ntr_glob);

void mem_PSV(int nseismograms,int ntr, int ns, int fdo3, int nd, float buffsize);

void model_freq_out_PSV(float ** ppi, float  **  rho, float **  pu, int iter, float freq);

void model_it_out_PSV(float ** ppi, float  **  rho, float **  pu, int nstage, int iter, float freq);

double obj_psv(struct wavePSV *wavePSV, struct wavePSV_PML *wavePSV_PML, struct matPSV *matPSV, struct fwiPSV *fwiPSV, struct mpiPSV *mpiPSV, 
struct seisPSV *seisPSV, struct seisPSVfwi *seisPSVfwi, struct acq *acq, float *hc, int nsrc, int nsrc_loc, int nsrc_glob, int ntr, int ntr_glob, 
int ns, int itest, int iter, float **Ws, float **Wr, int hin, int *DTINV_help, float eps_scale, MPI_Request * req_send, MPI_Request * req_rec);

void outseis_PSVfor(struct seisPSV *seisPSV, int *recswitch, int  **recpos, int  **recpos_loc, int ntr_glob, float ** srcpos, int ishot, int ns, int iter, FILE *FP);

void outseis_PSVres(struct seisPSV *seisPSV, struct seisPSVfwi *seisPSVfwi, int *recswitch, int  **recpos, int  **recpos_loc, int ntr_glob, float ** srcpos, int ishot, int ns, int nstage, FILE *FP);

void physics_PSV();

void precond_PSV(struct fwiPSV *fwiPSV, struct acq *acq, int nsrc, int ntr_glob, float ** taper_coeff, FILE *FP_GRAV);

void prepare_update_s_visc_PSV(float *etajm, float *etaip, float *peta, float **fipjp, float **pu,
float **puipjp, float **ppi, float **prho, float **ptaus, float **ptaup,
float **ptausipjp, float **f, float **g, float *bip, float *bjm,
float *cip, float *cjm, float ***dip, float ***d, float ***e);

void psv(struct wavePSV *wavePSV, struct wavePSV_PML *wavePSV_PML, struct matPSV *matPSV, struct fwiPSV *fwiPSV, struct mpiPSV *mpiPSV, 
         struct seisPSV *seisPSV, struct seisPSVfwi *seisPSVfwi, struct acq *acq, float *hc, int ishot, int nshots, int nsrc_loc, 
         int ns, int ntr, float **Ws, float **Wr, int hin, int *DTINV_help, int mode, MPI_Request * req_send, MPI_Request * req_rec);

void readmod_visc_PSV(float **rho, float **pi, float **u, float **qp,
                      float **qs, float **taus, float **taup, float *eta);

void readmod_elastic_PSV(float  **  rho, float **  pi, float **  u);

void RTM_PSV();

void RTM_PSV_out(struct fwiPSV *fwiPSV);

void RTM_PSV_out_shot(struct fwiPSV *fwiPSV, int ishot);

float step_length_est_psv(struct wavePSV *wavePSV, struct wavePSV_PML *wavePSV_PML, struct matPSV *matPSV, struct fwiPSV *fwiPSV, struct mpiPSV *mpiPSV, 
         struct seisPSV *seisPSV, struct seisPSVfwi *seisPSVfwi, struct acq *acq, float *hc, int iter, int nsrc, int ns, int ntr, int ntr_glob, float * epst1, 
         double * L2t, int nsrc_glob, int nsrc_loc, int *step1, int *step3, int nxgrav, int nygrav, int ngrav, float **gravpos, float *gz_mod, int NZGRAV, int ntr_loc, 
         float **Ws, float **Wr, int hin, int *DTINV_help, MPI_Request * req_send, MPI_Request * req_rec);

void stf_psv(struct wavePSV *wavePSV, struct wavePSV_PML *wavePSV_PML, struct matPSV *matPSV, struct fwiPSV *fwiPSV, struct mpiPSV *mpiPSV, struct seisPSV *seisPSV, 
             struct seisPSVfwi *seisPSVfwi, struct acq *acq, float *hc, int ishot, int nshots, int nsrc_loc, int nsrc, int ns, int ntr, int ntr_glob, int iter, float **Ws, 
             float **Wr, int hin, int *DTINV_help, MPI_Request * req_send, MPI_Request * req_rec);

void surface_elastic_PML_PSV(int ndepth, float ** vx, float ** vy, float ** sxx, float ** syy, float ** sxy, float  **  pi, float  **  u, float ** rho, 
			     float * hc, float * K_x, float * a_x, float * b_x, float ** psi_vxx);

void surface_visc_PML_PSV(int ndepth, float ** vx, float ** vy, float ** sxx, float ** syy, float ** sxy, float ***p, float ***q, float  **  ppi, float  **  pu, 
			  float **prho, float **ptaup, float **ptaus, float *etajm, float *peta, float * hc, float * K_x, float * a_x, float * b_x, float ** psi_vxx);

void store_LBFGS_PSV(float ** taper_coeff, int nsrc, float ** srcpos, int ** recpos, int ntr_glob, int iter, float ** waveconv, float ** gradp, float ** waveconv_u, 
float ** gradp_u, float ** waveconv_rho, float ** gradp_rho, float * y_LBFGS, float * s_LBFGS, float * q_LBFGS, float **ppi, float ** pu, float ** prho, int nxnyi, 
int LBFGS_pointer, int NLBFGS, int NLBFGS_vec);

void store_PCG_PSV(float * PCG_old, float ** waveconv, float ** waveconv_u, float ** waveconv_rho);

void update_s_elastic_PML_PSV(int nx1, int nx2, int ny1, int ny2,
int domain_nx, int domain_ny,
float **  vx, float **   vy, float **  ux, float **   uy, float **  uxy, float **   uyx, float **   sxx, float **   syy,
float **   sxy, float ** pi, float ** u, float ** uipjp, float ** absorb_coeff, float **rho, float *hc, int infoout,
float * K_x, float * a_x, float * b_x, float * K_x_half, float * a_x_half, float * b_x_half,
float * K_y, float * a_y, float * b_y, float * K_y_half, float * a_y_half, float * b_y_half,
float ** psi_vxx, float ** psi_vyy, float ** psi_vxy, float ** psi_vyx, int sws);

void update_s_visc_PML_PSV(int nx1, int nx2, int ny1, int ny2,
int domain_nx, int domain_ny,
float **  vx, float **   vy, float **  ux, float **   uy, float **  uxy, float **   uyx, float **   sxx, float **   syy,
float **   sxy, float ** pi, float ** u, float ** uipjp, float **rho, float *hc, int infoout,
float ***r, float ***p, float ***q, float **fipjp, float **f, float **g, float *bip, float *bjm, float *cip, float *cjm, float ***d, float ***e, float ***dip, 
float * K_x, float * a_x, float * b_x, float * K_x_half, float * a_x_half, float * b_x_half,
float * K_y, float * a_y, float * b_y, float * K_y_half, float * a_y_half, float * b_y_half,
float ** psi_vxx, float ** psi_vyy, float ** psi_vxy, float ** psi_vyx, int mode);

void update_v_PML_PSV(int nx1, int nx2, int ny1, int ny2, int nt,
float **  vx, float **  vxp1, float **  vxm1, float ** vy, float **  vyp1, float **  vym1, float **  uttx, float **  utty,float ** sxx, float ** syy,
float ** sxy, float  **rip, float **rjp, float **  srcpos_loc, float ** signals, float ** signals1, int nsrc, float ** absorb_coeff,
float *hc, int infoout,int sw, float * K_x, float * a_x, float * b_x, float * K_x_half, float * a_x_half, float * b_x_half,
float * K_y, float * a_y, float * b_y, float * K_y_half, float * a_y_half, float * b_y_half,
float ** psi_sxx_x, float ** psi_syy_y, float ** psi_sxy_y, float ** psi_syx_x,
int exact_elastic_psv_adjoint);

void zero_denise_elast_PSV(int ny1, int ny2, int nx1, int nx2, float ** vx, float ** vy, float ** sxx, float ** syy, float ** sxy, float ** vxm1, float ** vym1, 
float ** vxym1, float ** vxp1, float ** vyp1, float ** psi_sxx_x, float ** psi_sxy_x, float ** psi_vxx, float ** psi_vyx, float ** psi_syy_y, float ** psi_sxy_y, 
float ** psi_vyy, float ** psi_vxy, float ** psi_vxxs);

void zero_denise_visc_PSV(int ny1, int ny2, int nx1, int nx2, float ** vx, float ** vy, float ** sxx, float ** syy, float ** sxy, float ** vxm1, float ** vym1, 
float ** vxym1, float ** vxp1, float ** vyp1, float ** psi_sxx_x, float ** psi_sxy_x, float ** psi_vxx, float ** psi_vyx, float ** psi_syy_y, float ** psi_sxy_y, 
float ** psi_vyy, float ** psi_vxy, float ** psi_vxxs, float ***pr, float ***pp, float ***pq);

/* ------------- */
/* VTI functions */
/* ------------- */

void alloc_matVTI(struct matVTI *matVTI);

void ass_gradVTI(struct fwiPSV *fwiPSV, struct matVTI *matVTI, int iter);

void checkfd_ssg_VTI(FILE *fp, float ** prho, float ** c11, float ** c13, float ** c33, float ** c44, float *hc);

void FD_VTI();

double grad_obj_VTI(struct wavePSV *wavePSV, struct wavePSV_PML *wavePSV_PML, struct matVTI *matVTI, struct fwiPSV *fwiPSV, struct mpiPSV *mpiPSV, 
         struct seisPSV *seisPSV, struct seisPSVfwi *seisPSVfwi, struct acq *acq, float *hc, int iter, int nsrc, int ns, int ntr, int ntr_glob, int nsrc_glob, 
         int nsrc_loc, int ntr_loc, int nstage, float **We, float **Ws, float **Wr, float ** taper_coeff, int hin, int *DTINV_help, 
         MPI_Request * req_send, MPI_Request * req_rec);

void matcopy_elastic_VTI(float ** rho, float ** pi, float ** u);

void model_elastic_VTI(float  **  rho, float **  c11, float **  c13, float **  c33, float **  c44);

void physics_VTI();

void readmod_elastic_VTI(float  **  rho, float **  c11, float **  c13, float **  c33, float **  c44);

void RTM_VTI();

void seismo_ssg_VTI(int lsamp, int ntr, int **recpos, float **sectionvx, 
float **sectionvy, float **sectionp, float **sectioncurl, float **sectiondiv,
float **vx, float **vy, float **sxx, float **syy, float *hc);

void snap_VTI(FILE *fp,int nt, int nsnap, float **vx, float **vy, float **sxx, float **syy, float *hc);

void update_s_elastic_PML_VTI(int nx1, int nx2, int ny1, int ny2,
	float **  vx, float **   vy, float **  ux, float **   uy, float **  uxy, float **   uyx, float **   sxx, float **   syy,
	float **   sxy, float ** c11,  float ** c13, float ** c33, float ** c44h, float ** absorb_coeff, float *hc, int infoout,
        float * K_x, float * a_x, float * b_x, float * K_x_half, float * a_x_half, float * b_x_half,
        float * K_y, float * a_y, float * b_y, float * K_y_half, float * a_y_half, float * b_y_half,
        float ** psi_vxx, float ** psi_vyy, float ** psi_vxy, float ** psi_vyx, int mode);

void VTI(struct wavePSV *wavePSV, struct wavePSV_PML *wavePSV_PML, struct matVTI *matVTI, struct fwiPSV *fwiPSV, struct mpiPSV *mpiPSV, 
         struct seisPSV *seisPSV, struct seisPSVfwi *seisPSVfwi, struct acq *acq, float *hc, int ishot, int nshots, int nsrc_loc, 
         int ns, int ntr, float **Ws, float **Wr, int hin, int *DTINV_help, int mode, MPI_Request * req_send, MPI_Request * req_rec);

/* ------------- */
/* TTI functions */
/* ------------- */

void alloc_matTTI(struct matTTI *matTTI);

void checkfd_ssg_TTI(FILE *fp, float ** prho, float ** c11, float ** c13, float ** c33, float ** c44, float *hc);

void FD_TTI();

double grad_obj_TTI(struct wavePSV *wavePSV, struct wavePSV_PML *wavePSV_PML, struct matTTI *matTTI, struct fwiPSV *fwiPSV, struct mpiPSV *mpiPSV, 
         struct seisPSV *seisPSV, struct seisPSVfwi *seisPSVfwi, struct acq *acq, float *hc, int iter, int nsrc, int ns, int ntr, int ntr_glob, int nsrc_glob, 
         int nsrc_loc, int ntr_loc, int nstage, float **We, float **Ws, float **Wr, float ** taper_coeff, int hin, int *DTINV_help, 
         MPI_Request * req_send, MPI_Request * req_rec);

void model_elastic_TTI(float  **  rho, float **  c11, float **  c13, float **  c33, float **  c44, float **  theta);

void physics_TTI();

void readmod_elastic_TTI(float  **  rho, float **  c11, float **  c13, float **  c33, float **  c44, float ** theta);

void rot_el_tensor_TTI(struct matTTI *matTTI);

void RTM_TTI();

void update_s_elastic_PML_TTI(int nx1, int nx2, int ny1, int ny2,
	float **  vx, float **   vy, float **  ux, float **   uy, float **  uxy, float **   uyx, float **   sxx, float **   syy,
	float **   sxy, float ** d11,  float ** d13, float ** d15, float ** d15h, float ** d33, float ** d35, float ** d35h, float ** d55h, 
	float ** absorb_coeff, float *hc, int infoout, float * K_x, float * a_x, float * b_x, float * K_x_half, float * a_x_half, float * b_x_half,
        float * K_y, float * a_y, float * b_y, float * K_y_half, float * a_y_half, float * b_y_half,
        float ** psi_vxx, float ** psi_vyy, float ** psi_vxy, float ** psi_vyx, int mode);

void TTI(struct wavePSV *wavePSV, struct wavePSV_PML *wavePSV_PML, struct matTTI *matTTI, struct fwiPSV *fwiPSV, struct mpiPSV *mpiPSV, 
         struct seisPSV *seisPSV, struct seisPSVfwi *seisPSVfwi, struct acq *acq, float *hc, int ishot, int nshots, int nsrc_loc, 
         int ns, int ntr, float **Ws, float **Wr, int hin, int *DTINV_help, int mode, MPI_Request * req_send, MPI_Request * req_rec);

/* ------------- */
/* AC functions  */
/* ------------- */

void ac(struct waveAC *waveAC, struct waveAC_PML *waveAC_PML, struct matAC *matAC, struct fwiPSV *fwiPSV, struct mpiPSV *mpiPSV, 
        struct seisPSV *seisPSV, struct seisPSVfwi *seisPSVfwi, struct acq *acq, float *hc, int ishot, int nshots, int nsrc_loc, 
        int ns, int ntr, float **Ws, float **Wr, int hin, int *DTINV_help, int mode, MPI_Request * req_send, MPI_Request * req_rec);

void alloc_AC(struct waveAC *waveAC, struct waveAC_PML *waveAC_PML);

void alloc_fwiAC(struct fwiPSV *fwiPSV);

void alloc_matAC(struct matAC *matAC);

void ass_gradAC(struct fwiPSV *fwiPSV, struct matAC *matAC, int iter);

float calc_mat_change_test_AC(float  **  waveconv, float  **  waveconv_rho, float  **  rho, float  **  rhonp1, float **  pi, float **  pinp1, int iter, 
                          int epstest, float eps_scale, int itest);

void checkfd_acoustic(FILE *fp, float ** prho, float ** ppi, float *hc);

void dealloc_AC(struct waveAC *waveAC, struct waveAC_PML *waveAC_PML);

void exchange_p_AC(float ** p, float ** bufferlef_to_rig, float ** bufferrig_to_lef, float ** buffertop_to_bot, float ** bufferbot_to_top, 
                   MPI_Request * req_send, MPI_Request * req_rec);

void exchange_v_AC(float ** vx, float ** vy, float ** bufferlef_to_rig, float ** bufferrig_to_lef, float ** buffertop_to_bot, float ** bufferbot_to_top,
	MPI_Request * req_send, MPI_Request * req_rec);

void extract_LBFGS_AC( int iter, float ** waveconv, float ** gradp, float ** waveconv_rho, float ** gradp_rho, float **ppi, float ** prho, float * r_LBFGS);

void extract_PCG_AC(float * PCG_old, float ** waveconv, float ** waveconv_rho);

void FD_AC();

void FWI_AC();

double grad_obj_ac(struct waveAC *waveAC, struct waveAC_PML *waveAC_PML, struct matAC *matAC, struct fwiPSV *fwiPSV, struct mpiPSV *mpiPSV, 
         struct seisPSV *seisPSV, struct seisPSVfwi *seisPSVfwi, struct acq *acq, float *hc, int iter, int nsrc, int ns, int ntr, int ntr_glob, int nsrc_glob, 
         int nsrc_loc, int ntr_loc, int nstage, float **We, float **Ws, float **Wr, float ** taper_coeff, int hin, int *DTINV_help, 
         MPI_Request * req_send, MPI_Request * req_rec);

void matcopy_acoustic_AC(float ** rho, float ** pi);

void mem_fwiAC(int nseismograms, int ntr, int ns, int fdo3, int nd, float buffsize, int ntr_glob);

void model_freq_out_AC(float ** ppi, float  **  rho, int iter, float freq);

void model_it_out_AC(float ** ppi, float  **  rho, int nstage, int iter, float freq);

double obj_ac(struct waveAC *waveAC, struct waveAC_PML *waveAC_PML, struct matAC *matAC, struct fwiPSV *fwiPSV, struct mpiPSV *mpiPSV, 
         struct seisPSV *seisPSV, struct seisPSVfwi *seisPSVfwi, struct acq *acq, float *hc, int nsrc, int nsrc_loc, int nsrc_glob, int ntr, 
         int ntr_glob, int ns, int itest, int iter, float **Ws, float **Wr, int hin, int *DTINV_help, float eps_scale, MPI_Request * req_send, MPI_Request * req_rec);

void physics_AC();

void precond_AC(struct fwiPSV *fwiPSV, struct acq *acq, int nsrc, int ntr_glob, float ** taper_coeff, FILE *FP_GRAV);

void psource_AC(int nt, float ** p, float **  srcpos_loc, float ** signals, int nsrc, int sw);

void readmod_AC(float  **  rho, float **  pi);

void RTM_AC();

void RTM_AC_out(struct fwiPSV *fwiPSV);

void RTM_AC_out_shot(struct fwiPSV *fwiPSV, int ishot);

void seismo_AC(int lsamp, int ntr, int **recpos, float **sectionvx, 
float **sectionvy, float **sectionp, float **sectioncurl, float **sectiondiv,
float **vx, float **vy, float **p, float **pi, float **u, float **rho, float *hc);

void snap_AC(FILE *fp,int nt, int nsnap, float **vx, float **vy, float **p, float **u, float **pi, float *hc);

float step_length_est_ac(struct waveAC *waveAC, struct waveAC_PML *waveAC_PML, struct matAC *matAC, struct fwiPSV *fwiPSV, struct mpiPSV *mpiPSV, 
         struct seisPSV *seisPSV, struct seisPSVfwi *seisPSVfwi, struct acq *acq, float *hc, int iter, int nsrc, int ns, int ntr, int ntr_glob, float * epst1, 
         double * L2t, int nsrc_glob, int nsrc_loc, int *step1, int *step3, int nxgrav, int nygrav, int ngrav, float **gravpos, float *gz_mod, int NZGRAV, int ntr_loc, 
         float **Ws, float **Wr, int hin, int *DTINV_help, MPI_Request * req_send, MPI_Request * req_rec);

void stf_ac(struct waveAC *waveAC, struct waveAC_PML *waveAC_PML, struct matAC *matAC, struct fwiPSV *fwiPSV, struct mpiPSV *mpiPSV, struct seisPSV *seisPSV, 
             struct seisPSVfwi *seisPSVfwi, struct acq *acq, float *hc, int ishot, int nshots, int nsrc_loc, int nsrc, int ns, int ntr, int ntr_glob, int iter, float **Ws, 
             float **Wr, int hin, int *DTINV_help, MPI_Request * req_send, MPI_Request * req_rec);

void store_LBFGS_AC(float ** taper_coeff, int nsrc, float ** srcpos, int ** recpos, int ntr_glob, int iter, float ** waveconv, float ** gradp, float ** waveconv_rho, float ** gradp_rho, float * y_LBFGS, float * s_LBFGS, float * q_LBFGS, float **ppi, float ** prho, int nxnyi, int LBFGS_pointer, int NLBFGS, int NLBFGS_vec);

void store_PCG_AC(float * PCG_old, float ** waveconv, float ** waveconv_rho);

void surface_acoustic_PML_AC(int ndepth, float ** p);

void update_s_acoustic_PML_AC(int nx1, int nx2, int ny1, int ny2,
	float **  vx, float **   vy, float **  ux, float ** p,
	float ** pi, float ** absorb_coeff, float **rho, float *hc, int infoout,
        float * K_x, float * a_x, float * b_x, float * K_x_half, float * a_x_half, float * b_x_half,
        float * K_y, float * a_y, float * b_y, float * K_y_half, float * a_y_half, float * b_y_half,
        float ** psi_vxx, float ** psi_vyy, int mode);

void update_v_PML_AC(int nx1, int nx2, int ny1, int ny2, int nt,
	float **  vx, float **  vxp1, float **  vxm1, float ** vy, float **  vyp1, float **  vym1, float **  uttx, float **  utty, float ** p,
	float  **rip, float **rjp, float **  srcpos_loc, float ** signals, float ** signals1, int nsrc, float ** absorb_coeff,
	float *hc, int infoout,int sw, float * K_x, float * a_x, float * b_x, float * K_x_half, float * a_x_half, float * b_x_half,
        float * K_y, float * a_y, float * b_y, float * K_y_half, float * a_y_half, float * b_y_half,
        float ** psi_p_x, float ** psi_p_y);

void zero_denise_acoustic_AC(int ny1, int ny2, int nx1, int nx2, float ** vx, float ** vy, float ** p, 
                             float ** vxm1, float ** vxp1, float ** vyp1,
                             float ** psi_p_x, float ** psi_vxx, float ** psi_p_y, float ** psi_vyy, 
                             float ** psi_vxxs);

/* ------------- */
/* SH functions  */
/* ------------- */

void alloc_fwiSH(struct fwiSH *fwiSH);
void alloc_fwiSH_exact(struct fwiSH *fwiSH);

void alloc_matSH(struct matSH *matSH);

void alloc_seisSHfull(struct seisSH *seisSH, int ntr_glob);

void alloc_seisSHfwi(int ntr, int ntr_glob, int ns, struct seisSHfwi *seisSHfwi);

void alloc_seisSH(int ntr, int ns, struct seisSH *seisSH);

void alloc_SH(struct waveSH *waveSH, struct waveSH_PML *waveSH_PML);

void ass_gradSH(struct fwiSH *fwiSH, struct matSH *matSH, int iter);

void assemble_gradSH_exact(struct fwiSH *fwiSH, struct matSH *matSH,
                           struct mpiPSV *mpiPSV, MPI_Request *req_send,
                           MPI_Request *req_rec);

void ass_gradSH_visc(struct fwiSH *fwiSH, struct matSH *matSH, int iter);

void apply_inv_hessSH(struct fwiSH *fwiSH, struct matSH *matSH, int nshots);

void av_mu_SH(float ** u, float ** uip, float ** ujp, float ** rho);

void init_grad_coeff(struct fwiSH *fwiSH, struct matSH *matSH);

void inv_rho_SH(float ** rho, float ** rhoi);

float calc_mat_change_test_SH(float  **  waveconv_rho, float  **  waveconv_u, float  **  rho, 
			      float  **  rhonp1, float **  u, float **  unp1, int iter, int epstest, float eps_scale, int itest);

float calc_mat_change_test_SH_visc(float  **  waveconv_rho, float  **  waveconv_u, float  **  waveconv_ts, float  **  rho, 
			      float  **  rhonp1, float **  u, float **  unp1, float **  ts, float **  tsp1, int iter, 
			      int epstest, float eps_scale, int itest);

void calc_res_SH(struct seisSH *seisSH, struct seisSHfwi *seisSHfwi, int *recswitch, int  **recpos, int  **recpos_loc, int ntr_glob,  int ntr, int nsrc_glob, float ** srcpos, int ishot, int ns, int iter, int swstestshot);

void checkfd_elast_SH(FILE *fp, float ** prho, float ** pu, float *hc);

void checkfd_visc_SH(FILE *fp, float ** prho, float ** pu, float ** ptaus, float *peta, float *hc);

void dealloc_SH(struct waveSH *waveSH, struct waveSH_PML *waveSH_PML);

void eprecond_SH(float ** W, float ** vz);

void exchange_s_SH(float ** sxz, float ** syz, float ** bufferlef_to_rig, float ** bufferrig_to_lef, 
	           float ** buffertop_to_bot, float ** bufferbot_to_top, MPI_Request * req_send, 
		   MPI_Request * req_rec);

void exchange_v_SH(float ** vz, float ** bufferlef_to_rig, float ** bufferrig_to_lef, 
		   float ** buffertop_to_bot, float ** bufferbot_to_top,
	           MPI_Request * req_send, MPI_Request * req_rec);

int visco_sh_exchange_field_adjoint(
        float **bar_field, int nx, int ny, int vertical_depth,
        int horizontal_depth, int boundary, const int pos[3],
        int nproc_x, int nproc_y, const int index[5], MPI_Comm comm);

int exchange_v_SH_adjoint(
        float **bar_vz, int nx, int ny, int fdorder, int boundary,
        const int pos[3], int nproc_x, int nproc_y,
        const int index[5], MPI_Comm comm);

int exchange_s_SH_adjoint(
        float **bar_sxz, float **bar_syz, int nx, int ny, int fdorder,
        int boundary, const int pos[3], int nproc_x, int nproc_y,
        const int index[5], MPI_Comm comm);

void extract_LBFGS_SH( int iter, float ** waveconv_u, float ** gradp_u, float ** waveconv_rho, float ** gradp_rho, float ** pu, float ** prho, float * r_LBFGS);

void extract_LBFGS_SH_visc( int iter, float ** waveconv_u, float ** gradp_u, float ** waveconv_rho, float ** gradp_rho, float ** waveconv_ts, float ** gradp_ts, float ** pu, float ** prho,  float ** ptaus, float * r_LBFGS);

void extract_PCG_SH(float * PCG_old, float ** waveconv_u, float ** waveconv_rho);

void extract_PCG_SH_visc(float * PCG_old, float ** waveconv_u, float ** waveconv_rho, float ** waveconv_ts);

void FD_SH();

void FD_grad_SH();

void FWI_SH();

void FWI_SH_visc();

double grad_obj_sh(struct waveSH *waveSH, struct waveSH_PML *waveSH_PML, struct matSH *matSH, struct fwiSH *fwiSH, struct mpiPSV *mpiPSV, 
         struct seisSH *seisSH, struct seisSHfwi *seisSHfwi, struct acq *acq, float *hc, int iter, int nsrc, int ns, int ntr, int ntr_glob, int nsrc_glob, 
         int nsrc_loc, int ntr_loc, int nstage, float **We, float **Ws, float **Wr, float ** taper_coeff, int hin, int *DTINV_help, 
         MPI_Request * req_send, MPI_Request * req_rec);

double grad_obj_sh_visc(struct waveSH *waveSH, struct waveSH_PML *waveSH_PML, struct matSH *matSH, struct fwiSH *fwiSH, struct mpiPSV *mpiPSV, 
         struct seisSH *seisSH, struct seisSHfwi *seisSHfwi, struct acq *acq, float *hc, int iter, int nsrc, int ns, int ntr, int ntr_glob, int nsrc_glob, 
         int nsrc_loc, int ntr_loc, int nstage, float **We, float **Ws, float **Wr, float ** taper_coeff, int hin, int *DTINV_help, 
         MPI_Request * req_send, MPI_Request * req_rec);

void matcopy_elastic_SH(float ** rho, float ** u);

void matcopy_SH(float ** rho, float ** u, float ** taus);
int matcopy_SH_adjoint(float **bar_rho, float **bar_u, float **bar_taus);

void mem_SH(int nseismograms,int ntr, int ns, int fdo3, int nd, float buffsize);

void model_freq_out_SH(float  **  rho, float **  pu, int iter, float freq);

void model_freq_out_SH_visc(float **rho, float **primary, float **physical_q, int nstage, float freq);

void model_it_out_SH(float  **  rho, float **  pu, int nstage, int iter, float freq);

void model_it_out_SH_visc(float **rho, float **primary, float **physical_q, int nstage, int iter, float freq);

double obj_sh(struct waveSH *waveSH, struct waveSH_PML *waveSH_PML, struct matSH *matSH, struct fwiSH *fwiSH, struct mpiPSV *mpiPSV, 
         struct seisSH *seisSH, struct seisSHfwi *seisSHfwi, struct acq *acq, float *hc, int nsrc, int nsrc_loc, int nsrc_glob, int ntr, 
         int ntr_glob, int ns, int itest, int iter, float **Ws, float **Wr, int hin, int *DTINV_help, float eps_scale, MPI_Request * req_send, MPI_Request * req_rec);

void outseis_SHfor(struct seisSH *seisSH, int *recswitch, int  **recpos, int  **recpos_loc, int ntr_glob, float ** srcpos, int ishot, int ns, int iter, FILE *FP);

void outseis_SHres(struct seisSH *seisSH, struct seisSHfwi *seisSHfwi, int *recswitch, int  **recpos, int  **recpos_loc, int ntr_glob, float ** srcpos, int ishot, int ns, int nstage, FILE *FP);

void physics_SH();

void PML_pro_SH(float * d_x, float * K_x, float * alpha_prime_x, float * a_x, float * b_x, 
            float * d_x_half, float * K_x_half, float * alpha_prime_x_half, float * a_x_half, float * b_x_half,
            float * d_y, float * K_y, float * alpha_prime_y, float * a_y, float * b_y, 
            float * d_y_half, float * K_y_half, float * alpha_prime_y_half, float * a_y_half, float * b_y_half);

void precond_SH(struct fwiSH *fwiSH, struct acq *acq, int nsrc, int ntr_glob, float ** taper_coeff, FILE *FP_GRAV);

void prepare_update_s_visc_SH(float *etajm, float *etaip, float *peta, float **fipjp, float **pujp, 
		float **puip, float **prho, float **ptaus, float **ptausipjp, float **f, float **g, 
		float *bip, float *bjm, float *cip, float *cjm, float ***dip, float ***d, float ***e);

int visco_sh_gsls_local_derivatives(
        int mechanisms, double dt, double unrelaxed_modulus, double tau,
        double reference_sum, const double *eta, const double *b,
        double *f_tau, double *f_modulus, double *c_tau,
        double *c_modulus);

int visco_sh_gsls_local_vjp(
        int mechanisms, double dt, double strain, double bar_s_next,
        const double *bar_r_next, double forward_f,
        const double *forward_a, const double *forward_c,
        double f_tau, double f_modulus, const double *c_tau,
        const double *c_modulus, double *bar_s_prev,
        double *bar_r_prev, double *bar_strain, double *g_tau,
        double *g_modulus);

int visco_sh_stress_cpml_select_x(
        int i, int nx2, int fw, int boundary, int pos_x, int nproc_x,
        const float *K_x_half, const float *a_x_half,
        const float *b_x_half, int *active, int *aux_index,
        double *K, double *a, double *b);

int visco_sh_stress_cpml_select_y(
        int j, int ny2, int fw, int free_surface, int pos_y, int nproc_y,
        const float *K_y, const float *a_y, const float *b_y,
        const float *K_y_half, const float *a_y_half,
        const float *b_y_half, int *active, int *aux_index,
        double *K, double *a, double *b);

int visco_sh_stress_cpml_local_vjp(
        int active, double K, double a, double b, double bar_e,
        double bar_psi_next, double *bar_e_raw, double *bar_psi_prev);

int visco_sh_stress_spatial_local_vjp(
        int fdorder, double dh, const float *hc, double bar_e_raw_x,
        double bar_e_raw_y, double *bar_vz_patch, int patch_rows,
        int patch_stride, int center_row, int center_col);

int update_s_visc_PML_SH_adjoint_point(
        int fdorder, int mechanisms, double dh, double dt,
        const float *hc, const int cpml_active[2],
        const double cpml_K[2], const double cpml_a[2],
        const double cpml_b[2], const double strain[2],
        const double bar_stress_next[2],
        const double *bar_memory_x_next,
        const double *bar_memory_y_next, const double forward_f[2],
        const double *forward_a_x, const double *forward_a_y,
        const double *forward_c_x, const double *forward_c_y,
        const double f_tau[2], const double f_modulus[2],
        const double *c_tau_x, const double *c_tau_y,
        const double *c_modulus_x, const double *c_modulus_y,
        const double bar_psi_next[2], double bar_stress_prev[2],
        double *bar_memory_x_prev, double *bar_memory_y_prev,
        double bar_psi_prev[2], double *bar_vz_patch, int patch_rows,
        int patch_stride, int center_row, int center_col,
        double g_tau[2], double g_modulus[2]);

int visco_sh_velocity_cpml_select_x(
        int i, int nx2, int fw, int boundary, int pos_x, int nproc_x,
        const float *K_x, const float *a_x, const float *b_x,
        int *active, int *aux_index, double *K, double *a, double *b);

int visco_sh_velocity_cpml_select_y(
        int j, int ny2, int fw, int free_surface, int pos_y, int nproc_y,
        const float *K_y, const float *a_y, const float *b_y,
        int *active, int *aux_index, double *K, double *a, double *b);

int visco_sh_velocity_cpml_local_vjp(
        int active, double K, double a, double b, double bar_q,
        double bar_psi_next, double *bar_d_raw, double *bar_psi_prev);

int visco_sh_velocity_spatial_local_vjp(
        int fdorder, const float *hc, double bar_dx, double bar_dy,
        double *bar_sxz_patch, double *bar_syz_patch, int patch_rows,
        int patch_stride, int center_row, int center_col);

int update_v_PML_SH_adjoint_point(
        int fdorder, double dt, double dh, float rhoi, const float *hc,
        const int cpml_active[2], const double cpml_K[2],
        const double cpml_a[2], const double cpml_b[2],
        double bar_vz_next, const double bar_psi_next[2],
        double *bar_vz_prev, double bar_psi_prev[2],
        double *bar_sxz_patch, double *bar_syz_patch, int patch_rows,
        int patch_stride, int center_row, int center_col);

int visco_sh_receiver_velocity_sampling_vjp(
        int nrec, const int *rec_x, const int *rec_y,
        const double *bar_data, double *bar_vz, int rows, int stride);

int visco_sh_velocity_source_injection_vjp(
        int rows, int stride, const double *bar_vz_after,
        double *bar_vz_before, int nsrc, const int *src_x,
        const int *src_y, const int *source_type, double *bar_signal);

int visco_sh_full_state_adjoint_step(
        const struct visco_sh_full_step_config *config,
        struct visco_sh_full_state *bar_next_work,
        struct visco_sh_full_state *bar_prev,
        double *bar_signal);

int visco_sh_full_state_adjoint_step_material(
        const struct visco_sh_full_step_config *config,
        struct visco_sh_full_state *bar_next_work,
        struct visco_sh_full_state *bar_prev,
        double *bar_signal,
        const struct visco_sh_material_adjoint_step_context *material);

/* Exact reverse-time composition of the fixed-material full-state step.
 * Receiver and source cotangent series are time-major:
 *   bar_receiver_series[n * nrec + receiver]
 *   bar_signal_series[n * nsrc + source]
 * for chronological forward indices n = 0, ..., nsteps - 1.  The terminal
 * and scratch states are mutable workspaces; bar_initial is overwritten and
 * owns the result for every positive nsteps, independent of parity. */
int visco_sh_reverse_time_adjoint(
        const struct visco_sh_full_step_config *base_config,
        int nsteps,
        const double *bar_receiver_series,
        struct visco_sh_full_state *bar_terminal_work,
        struct visco_sh_full_state *bar_initial,
        struct visco_sh_full_state *scratch,
        double *bar_signal_series);

/* Material-aware C7c-b2 companion.  It preserves the locked fixed-material
 * state transpose, uses trajectory->steps[n] at reverse step n, accumulates
 * native contributions without weight, then applies the locked C7c-a
 * direct discrete-time sum and distributed physical mapping exactly once.
 * The integrated path is intentionally restricted to trajectory dtinv == 1. */
int visco_sh_reverse_time_adjoint_material(
        const struct visco_sh_full_step_config *base_config,
        int nsteps,
        const double *bar_receiver_series,
        struct visco_sh_full_state *bar_terminal_work,
        struct visco_sh_full_state *bar_initial,
        struct visco_sh_full_state *scratch,
        double *bar_signal_series,
        const struct visco_sh_reverse_time_material_context *material);

/* SH-CUDA-01: gradient tail for shot sums formed on the CUDA device. */
int visco_sh_reverse_time_material_from_sums(
        const struct visco_sh_full_step_config *base_config, int nsteps,
        const struct visco_sh_reverse_time_material_context *material,
        struct visco_sh_native_material_gradient_fields *sum_native);

/* SH-CUDA-01 backend selection DENISE_SH_BACKEND (src/SH/sh_backend.c;
 * the plain denise rejects cuda, denise_cuda builds it with
 * DENISE_ENABLE_CUDA_SH).  docs/sh_cuda_01_contract.md
 * The definitions are declared weak, as the SH-K8 shot-group hooks below:
 * standalone unit harnesses that link single SH files without
 * sh_backend.c stay on the CPU path.  The program links them (src/Makefile). */
void denise_sh_backend_preflight_impl(void) __attribute__((weak));
int denise_sh_backend_cuda_impl(void) __attribute__((weak));
void denise_sh_cuda_history_plan(int ntr, int nsrc) __attribute__((weak));
void denise_sh_cuda_forward(struct waveSH *waveSH, struct waveSH_PML *waveSH_PML,
        struct matSH *matSH, struct seisSH *seisSH, struct acq *acq, float *hc,
        int ishot, int nshots, int nsrc_loc, int ntr, float **Ws, int *DTINV_help,
        int mode, int keep_history) __attribute__((weak));
int denise_sh_cuda_gradient_reverse(const struct visco_sh_full_step_config *cfg,
        const double *bar_receiver,
        const struct visco_sh_reverse_time_material_context *material) __attribute__((weak));
static inline void denise_sh_backend_preflight(void) {
   if (denise_sh_backend_preflight_impl) denise_sh_backend_preflight_impl();
}
static inline int denise_sh_backend_cuda(void) {
   return denise_sh_backend_cuda_impl ? denise_sh_backend_cuda_impl() : 0;
}

int visco_sh_exact_objective_gradient_shot(
        const struct visco_sh_exact_shot_request *request,
        struct visco_sh_exact_shot_result *result);

int visco_sh_exact_objective_shot(
        const struct visco_sh_exact_objective_shot_request *request,
        struct visco_sh_exact_objective_shot_result *result);

int visco_sh_exact_objective_gradient(
        const struct visco_sh_exact_multi_shot_request *request,
        struct visco_sh_exact_multi_shot_result *result);

int visco_sh_exact_objective(
        const struct visco_sh_exact_multi_shot_request *request,
        struct visco_sh_exact_multi_shot_result *result);

/* FWI-OBJECTIVE-ONLY-01: the same evaluation; shot_objectives (NULL or one
 * value per shot) takes the shot objectives in shot order. */
int visco_sh_exact_objective_shots(
        const struct visco_sh_exact_multi_shot_request *request,
        struct visco_sh_exact_multi_shot_result *result,
        double *shot_objectives);

/* SH-K8 shot groups (docs/sh_k8_shot_parallel_contract.md).  The exact SH
 * path computes every model-space quantity redundantly in each group on the
 * group communicator (Koehn's SHOT_COMM, congruent to MPI_COMM_WORLD with one
 * group).  Shot ishot is computed by group (ishot-1) % G in round
 * (ishot-1) / G; the contributions of a round are gathered over DOMAIN_COMM
 * and added in shot order (src/SH/visco_sh_exact_shot_groups.c).
 * The *_impl definitions are declared weak: standalone unit harnesses that
 * link single SH files without the DENISE driver have no shot groups and fall
 * back to one group on MPI_COMM_WORLD.  The program links the definitions
 * (src/Makefile) and FWI_SH_visc.c rejects NCOLORS > 1 without them. */
MPI_Comm visco_sh_exact_shot_comm_impl(void) __attribute__((weak));
int visco_sh_exact_group_count_impl(void) __attribute__((weak));
int visco_sh_exact_group_index_impl(void) __attribute__((weak));
int visco_sh_exact_round_gather_impl(const double *head, int nhead, double *heads,
        const float *fields, int nfield, float *all_fields) __attribute__((weak));
static inline MPI_Comm denise_sh_group_comm(void) {
   return visco_sh_exact_shot_comm_impl ? visco_sh_exact_shot_comm_impl() : MPI_COMM_WORLD;
}
static inline int visco_sh_exact_group_count(void) {
   return visco_sh_exact_group_count_impl ? visco_sh_exact_group_count_impl() : 1;
}
static inline int visco_sh_exact_group_index(void) {
   return visco_sh_exact_group_index_impl ? visco_sh_exact_group_index_impl() : 0;
}
/* Collective over DOMAIN_COMM with G > 1; a copy with one group.
 * heads[g*nhead + k] and all_fields[g*nfield + n] receive group g's
 * contribution.  Returns 0, -1 (arguments) or -2 (communication). */
static inline int visco_sh_exact_round_gather(const double *head, int nhead, double *heads,
        const float *fields, int nfield, float *all_fields) {
   if (visco_sh_exact_round_gather_impl)
      return visco_sh_exact_round_gather_impl(head, nhead, heads, fields, nfield, all_fields);
   if ((nhead < 1) || (nfield < 0) || (head == NULL) || (heads == NULL) ||
         ((nfield > 0) && ((fields == NULL) || (all_fields == NULL))))
      return -1;
   memcpy(heads, head, (size_t)nhead * sizeof(double));
   if (nfield > 0) memcpy(all_fields, fields, (size_t)nfield * sizeof(float));
   return 0;
}

/* SH-S2 data-space operators (src/SH/visco_sh_exact_data_operators.c),
 * local, no MPI; contract docs/sh_s2_data_operators_contract.md. */
int visco_sh_exact_read_picks(const char *prefix, int ishot, int ntr_glob,
                              float *picks);
int visco_sh_exact_data_weights(double *weight, int nrec_local, int ns,
        int **recpos, int **recpos_loc, float source_x, float source_y,
        float dh, float dt, int timewin, float gamma, float twin_minus,
        float twin_plus, const float *picks, int offset_mute, float offsetc,
        int mask_last_sample);
/* Parts of visco_sh_exact_data_weights, shared with SH-FENSTER-01: the
 * binary32 offset of a global receiver and the window weights of one trace. */
float visco_sh_exact_trace_offset(int **recpos, int global, float source_x,
        float source_y, float dh);
int visco_sh_exact_offset_muted(float offset, int offset_mute, float offsetc);
void visco_sh_exact_window_weights(double *w, int ns, float dt, float gamma,
        double t_lo, double t_hi);

/* SH-FENSTER-01: windows from the table of record 208
 * (src/SH/visco_sh_exact_windows.c).  The wrappers use the three weak hooks;
 * stub harnesses without this file have no table. */
const struct visco_sh_exact_window_set *visco_sh_exact_windows_impl(void)
        __attribute__((weak));
int visco_sh_exact_windows_shot_weights_impl(const struct acq *acquisition,
        int ishot, int nrec_local, int nrec_global, int ns, double **weight)
        __attribute__((weak));
int visco_sh_exact_windows_record_impl(const struct acq *acquisition,
        int ishot, int nrec_local, int nrec_global, int ns, float **observed)
        __attribute__((weak));
static inline const struct visco_sh_exact_window_set *visco_sh_exact_windows(void) {
   return visco_sh_exact_windows_impl ? visco_sh_exact_windows_impl() : NULL;
}
static inline int visco_sh_exact_windows_shot_weights(const struct acq *acquisition,
        int ishot, int nrec_local, int nrec_global, int ns, double **weight) {
   return visco_sh_exact_windows_shot_weights_impl ?
          visco_sh_exact_windows_shot_weights_impl(acquisition, ishot, nrec_local,
                  nrec_global, ns, weight) : -1;
}
/* Per-trace values of the evaluated shot for the reports; collective on the
 * shot group.  0 without a table. */
static inline int visco_sh_exact_windows_record(const struct acq *acquisition,
        int ishot, int nrec_local, int nrec_global, int ns, float **observed) {
   if (visco_sh_exact_windows() == NULL) return 0;
   return visco_sh_exact_windows_record_impl ?
          visco_sh_exact_windows_record_impl(acquisition, ishot, nrec_local,
                  nrec_global, ns, observed) : -1;
}
/* Driver interface.  A nonzero status comes with its reason as text. */
int visco_sh_exact_windows_load(const char *file, int stagemax, char *reason, size_t size);
int visco_sh_exact_windows_in_stage(int stage);
int visco_sh_exact_windows_stage_config(int stage, char *reason, size_t size);
int visco_sh_exact_windows_prepare(int stage, int nshots, int nrec_global,
        const struct acq *acquisition, char *reason, size_t size);
int visco_sh_exact_windows_create_reports(void);
int visco_sh_exact_windows_stage_begin(int stage);
int visco_sh_exact_windows_report(int stage, int iteration, double objective);
void visco_sh_exact_windows_free(void);

/* SH-S3 source time function estimation; contract docs/sh_s3_stf_contract.md.
 * Estimator (src/SH/visco_sh_exact_stf.c): local, no MPI.  0-based arrays:
 * g[i*nt+n], d[i*nt+n] and w[i*nt+n] (or w == NULL) belong to sample n+1. */
struct visco_sh_exact_stf_problem {
   int ntr, nt, nw;
   const float *g;      /* basis traces: receiver traces of F(m; B e_1) */
   const float *d;      /* filtered observed traces B d */
   const double *w;     /* SH-S2 data weights or NULL */
};
double visco_sh_exact_stf_mean_diag(const struct visco_sh_exact_stf_problem *p);
int visco_sh_exact_stf_solve(const struct visco_sh_exact_stf_problem *p, double eps,
                             double tol, int maxit, double *v, int *iterations,
                             double *relres);
int visco_sh_exact_stf_terms(const struct visco_sh_exact_stf_problem *p, const double *v,
                             double eps, double *data_term, double *eps_term);
/* Per-shot glue and stage state (src/SH/visco_sh_exact_stf_shot.c). */
int visco_sh_exact_stf_nw(void);
int visco_sh_exact_stf_config_valid(void);
/* SH-QUELLSIGNAL-01 (records 209-210; docs/sh_quellsignal_01_contract.md):
 * at least VISCO_SH_EXACT_STF_MIN_TRACES traces per shot enter the estimation
 * if one of the records is set. */
#define VISCO_SH_EXACT_STF_MIN_TRACES 4
int visco_sh_exact_stf_selection_on(void);
int visco_sh_exact_stf_offset_used(float offset);
const char *visco_sh_exact_stf_selection_violated(void);
int visco_sh_exact_stf_active(void);
int visco_sh_exact_stf_stage_begin(int stage, int nshots);
int visco_sh_exact_stf_write(const char *prefix, int stage, int iteration);
int visco_sh_exact_stf_max_iterations(void);
double visco_sh_exact_stf_shot_data_term(void);
int visco_sh_exact_stf_prepare_shot(
        const struct visco_sh_exact_multi_shot_request *request, int ishot,
        int nshots, int nsrc_local, int nrec_local, int nrec_global,
        double **data_weight, double *phi_shot);

/* Collective on MPI_COMM_WORLD with the normal model topology and Bsend
 * buffer installed. Physical Q is authoritative; no input Tau is accepted.
 * All input storage and target storage must be disjoint, including Base
 * caches. Target is already allocated for NX/NY/L: pu/prho/ptaus include
 * 0..NY+1 x 0..NX+1 halos; Q and derived fields need owned cells only.
 * Configuration must match the immutable global L/FL/DT and physical-Q
 * approximation settings. Target mutation starts only after global validation
 * succeeds; validation failure leaves every target unchanged. */
struct visco_sh_exact_material_preparation_request {
    float **primary, **rho, **physical_q;
    struct matSH *target;
    int mechanisms;
    float dt;
    const float *frequencies_hz, *peta;
};

int visco_sh_exact_prepare_visco_material(
        const struct visco_sh_exact_material_preparation_request *request);

int visco_sh_exact_build_steepest_subtractive_step(
        const struct visco_sh_exact_optimizer_boundary *boundary);

/* SH-OPT-SCALE-01 (docs/sh_opt_scale_01_contract.md): optional class-scaled
 * direction p_k = M * w_k * s_k * g_k and CPML update mask.  Mode 0 or a NULL
 * scaling reproduces visco_sh_exact_build_steepest_subtractive_step. */
struct visco_sh_exact_step_scaling {
   int scaling_mode;                 /* 0 identity, 1 RMS, 2 MAX            */
   float **base_primary;             /* current base model, local NY x NX   */
   float **base_rho;
   float **base_q;
   float **update_mask;              /* 1.0f or 0.0f per local cell          */
   float weight_primary, weight_rho, weight_q;  /* effective class weights   */
};

int visco_sh_exact_build_scaled_steepest_step(
        const struct visco_sh_exact_optimizer_boundary *boundary,
        const struct visco_sh_exact_step_scaling *scaling);

int visco_sh_exact_build_update_mask(float **mask, int nx, int ny,
        int pos_x, int pos_y, int nprocx, int nprocy,
        int fw, int free_surf, int boundary);

/* SH-PRECOND-01 (docs/sh_precond_01_contract.md): illumination
 * preconditioner P = 1/(W + eps*W_max) in front of the SH-OPT-SCALE-01 class
 * scaling, and the adaptive initial step of the unchanged line search. */
struct visco_sh_exact_precond_request {
   int precond_mode;        /* 1 source energy, 2 source energy x receiver line */
   int nx, ny;
   float epsilon;           /* stabilisation, 0 < epsilon <= 1 */
   float **source_energy;   /* W_s >= 0, summed over all shots */
   float **receiver_term;   /* R > 0; read in mode 2 only */
   float **update_mask;     /* exactly 0.0f or 1.0f */
   float **precond;         /* output P */
};

/* Shared binary32 arithmetic of contract 2.1, inlined so that the forward
 * loop in sh_visc.c needs no new link-time dependency. */
static inline void visco_sh_exact_energy_step(float **energy, float **field,
                                              int nx, int ny) {
    int i, j;
    float value;

    for (j = 1; j <= ny; ++j) {
        for (i = 1; i <= nx; ++i) {
            value = field[j][i];
            energy[j][i] += value * value;
        }
    }
}

void visco_sh_exact_accumulate_energy(float **energy, float **field,
                                      int nx, int ny);

int visco_sh_exact_build_receiver_line_term(float **term, int nx, int ny,
        int pos_x, int pos_y, double x_min, double x_max);

int visco_sh_exact_build_illumination_precond(
        const struct visco_sh_exact_precond_request *request);

int visco_sh_exact_build_preconditioned_step(
        const struct visco_sh_exact_optimizer_boundary *boundary,
        const struct visco_sh_exact_step_scaling *scaling,
        float **precond, float **work_primary, float **work_rho,
        float **work_q);

float visco_sh_exact_initial_alpha(float eps_scale, int adaptive,
        float factor, int iteration, float previous_alpha);

/* SH-MASK (task packet SH-MASKE 2026-11-26): update mask from file
 * (SWS_TAPER_FILE/TFILE) and source taper (SWS_TAPER_GRAD_SOURCES,
 * SRTSHAPE 3, SRTRADIUS, FILTSIZE) at the exact SH optimizer boundary. */
struct visco_sh_exact_mask_report {
   double fixed_change_max;   /* max |trial - base| on fixed cells, all classes */
   double taper_share;        /* L2 share of the primary change with T < 1, -1 off */
   double max_change;         /* max |primary change| */
   int max_i, max_j;          /* its global cell (1-based) */
};

int visco_sh_exact_apply_mask_file(float **mask, int nx, int ny, int pos_x,
        int pos_y, int nxg, int nyg, const char *tfile);

int visco_sh_exact_build_source_taper(float **taper, float **mask, int nx,
        int ny, int pos_x, int pos_y, float dh, float **srcpos, int nsrc,
        float radius, int filtsize);

int visco_sh_exact_apply_taper_metric(float **metric, float **taper, int nx,
        int ny);

int visco_sh_exact_mask_change_report(float **base[3], float **trial[3],
        float **mask, float **taper, int nx, int ny, int pos_x, int pos_y,
        int nyg, struct visco_sh_exact_mask_report *report);

/* SH-PRECOND-TOPO-01 (docs/sh_precond_topo_01_contract.md): receiver-sum
 * term (record 138), receiver taper (139-141), topography depth taper
 * (141-143) and its depth gain (144-145) at the exact SH optimizer boundary. */
int visco_sh_exact_build_receiver_sum_term(float **term, int nx, int ny,
        int pos_x, int pos_y, int **recpos, int ntr);

int visco_sh_exact_build_receiver_taper(float **taper, int nx, int ny,
        int pos_x, int pos_y, float dh, int **recpos, int ntr, float radius,
        float floor_value);

int visco_sh_exact_build_topo_taper(float **taper, float **mask, int nx,
        int ny, int pos_x, int pos_y, int nxg, float dh, float length,
        float floor_value);

int visco_sh_exact_taper_minimum(float **taper, float **other, int nx,
        int ny);

int visco_sh_exact_build_topo_gain(float **gain, float **mask, int nx,
        int ny, int pos_x, int pos_y, int nxg, float dh, float length,
        float exponent, float clip);

int visco_sh_exact_apply_topo_gain(float **taper, float **gain, int nx,
        int ny);

/* SH-LBFGS-01 (docs/sh_lbfgs_01_contract.md): limited-memory BFGS direction
 * in class-scaled variables with H0 = gamma * diag(w * P). */
#define VISCO_SH_EXACT_LBFGS_MAX_MEMORY 20

/* Opaque state: members are private to src/SH/visco_sh_exact_lbfgs.c.
 * Zero-initialise before visco_sh_exact_lbfgs_init. */
struct visco_sh_exact_lbfgs {
   int initialised, stage_ready;
   int nx, ny, memory;
   int count, first, have_previous;
   int previous_active[3];
   double sigma[3];
   float *pairs;      /* memory x (s, y) x 3 classes x nx*ny */
   float *previous;   /* (base, gradient) x 3 classes x nx*ny */
   double *work;      /* (q, r) x 3 classes x nx*ny */
   double *rho, *sy, *alpha;
};

struct visco_sh_exact_lbfgs_request {
   int nx, ny;                                    /* must equal init */
   float **base_primary, **base_rho, **base_q;    /* current base m_k */
   float **grad_primary, **grad_rho, **grad_q;    /* raw gradient g_k at m_k */
   float **update_mask;                           /* exactly 0.0f or 1.0f */
   float **precond;                               /* P_k, or NULL: P == 1 */
   float weight_primary, weight_rho, weight_q;    /* effective weights */
   float **step_primary, **step_rho, **step_q;    /* in: fallback; out */
   /* SH-SPATFILTER-01: optional symmetric operator S of the initial metric
    * H0 = D^(1/2) S D^(1/2); applied in place to one class field in the
    * layout (j-1)*nx + (i-1), collective. NULL: H0 = D (unchanged). */
   int (*metric_apply)(void *context, double *field);
   void *metric_context;
   /* SH-SCHRANKEN-01: cells taken out of the primary class for this
    * direction (exactly 0.0f or 1.0f); pairs, gamma and the update mask stay
    * complete. NULL: none (unchanged). */
   float **blocked;
};

struct visco_sh_exact_lbfgs_report {
   int action;          /* 0 sd_empty, 1 sd_reset, 2 sd_fallback, 3 lbfgs */
   int pair;            /* 0 none, 1 stored, 2 skipped */
   int pairs_used;
   double curvature, gamma, descent, kappa;
   double sigma[3];
};

int visco_sh_exact_lbfgs_init(struct visco_sh_exact_lbfgs *lbfgs,
                              int nx, int ny, int memory);
void visco_sh_exact_lbfgs_free(struct visco_sh_exact_lbfgs *lbfgs);
int visco_sh_exact_lbfgs_begin_stage(struct visco_sh_exact_lbfgs *lbfgs,
        float **base_primary, float **base_rho, float **base_q,
        float **update_mask);
void visco_sh_exact_lbfgs_get_sigma(const struct visco_sh_exact_lbfgs *lbfgs,
                                    double sigma[3]);
int visco_sh_exact_lbfgs_step(struct visco_sh_exact_lbfgs *lbfgs,
        const struct visco_sh_exact_lbfgs_request *request,
        struct visco_sh_exact_lbfgs_report *report);

/* SH-SPATFILTER-01 (docs/sh_spatfilter_01_contract.md): S = K^T K, a
 * row-normalised Gaussian K over the update mask, in the initial metric of
 * the exact SH search direction. Zero-initialise the state. */
struct visco_sh_exact_spatfilter {
   int ready, mode;
   int nx, ny, pos_x, pos_y, nxg, nyg;
   double cbar;                       /* mean Vs over the mask */
   double sx_min, sx_max, sz_min, sz_max;   /* widths in cells */
   double *mask, *norm;               /* global nyg x nxg */
   double *sx, *sz;                   /* global widths (mode 4) */
   double *a, *b, *c;                 /* global work */
   double *local;                     /* own cells, nx*ny */
};

int visco_sh_exact_spatfilter_begin_stage(struct visco_sh_exact_spatfilter *f,
        int mode, float wd_damp, float wd_damp1, float fc_end, float dh,
        int invmat1, float **base_primary, float **base_rho, float **update_mask,
        int nx, int ny, int pos_x, int pos_y, int nxg, int nyg);
void visco_sh_exact_spatfilter_free(struct visco_sh_exact_spatfilter *f);
int visco_sh_exact_spatfilter_apply(void *context, double *field);
int visco_sh_exact_spatfilter_apply_global(const struct visco_sh_exact_spatfilter *f,
        const double *in, double *out);
int visco_sh_exact_spatfilter_build_step(struct visco_sh_exact_spatfilter *f,
        const struct visco_sh_exact_optimizer_boundary *boundary,
        const struct visco_sh_exact_step_scaling *scaling, float **metric,
        float **work_primary, float **work_rho, float **work_q);

int visco_sh_exact_build_trial_parameter_state(
        const struct visco_sh_exact_trial_state_request *request);

int visco_sh_exact_trial_objective(
        const struct visco_sh_exact_trial_objective_request *request,
        struct visco_sh_exact_trial_objective_result *result);

int step_length_est_sh_visc_exact(
        const struct visco_sh_exact_line_search_request *request,
        struct visco_sh_exact_line_search_result *result);

void readmod_elastic_SH(float  **rho, float **u);

void readmod_visc_SH(float **rho, float **u, float **qs, float **taus, float *eta);

void RTM_SH_out_shot(struct fwiSH *fwiSH, int ishot);

void saveseis_glob_SH(FILE *fp, float **sectionvz, int  **recpos, int  **recpos_loc, int ntr, float ** srcpos, int ishot, int ns, int iter);

void sh(struct waveSH *waveSH, struct waveSH_PML *waveSH_PML, struct matSH *matSH, struct fwiSH *fwiSH, struct mpiPSV *mpiPSV, 
         struct seisSH *seisSH, struct seisSHfwi *seisSHfwi, struct acq *acq, float *hc, int ishot, int nshots, int nsrc_loc, 
         int ns, int ntr, float **Ws, float **Wr, int hin, int *DTINV_help, int mode, MPI_Request * req_send, MPI_Request * req_rec);	  

void sh_visc(struct waveSH *waveSH, struct waveSH_PML *waveSH_PML, struct matSH *matSH, struct fwiSH *fwiSH, struct mpiPSV *mpiPSV, 
         struct seisSH *seisSH, struct seisSHfwi *seisSHfwi, struct acq *acq, float *hc, int ishot, int nshots, int nsrc_loc, 
         int ns, int ntr, float **Ws, float **Wr, int hin, int *DTINV_help, int mode, MPI_Request * req_send, MPI_Request * req_rec);	  

void sh_visc_with_material_trajectory(struct waveSH *waveSH, struct waveSH_PML *waveSH_PML, struct matSH *matSH, struct fwiSH *fwiSH, struct mpiPSV *mpiPSV,
         struct seisSH *seisSH, struct seisSHfwi *seisSHfwi, struct acq *acq, float *hc, int ishot, int nshots, int nsrc_loc,
         int ns, int ntr, float **Ws, float **Wr, int hin, int *DTINV_help, int mode, MPI_Request * req_send, MPI_Request * req_rec,
         struct visco_sh_material_observable_trajectory *trajectory);


float step_length_est_sh(struct waveSH *waveSH, struct waveSH_PML *waveSH_PML, struct matSH *matSH, struct fwiSH *fwiSH, struct mpiPSV *mpiPSV, 
         struct seisSH *seisSH, struct seisSHfwi *seisSHfwi, struct acq *acq, float *hc, int iter, int nsrc, int ns, int ntr, int ntr_glob, float * epst1, 
         double * L2t, int nsrc_glob, int nsrc_loc, int *step1, int *step3, int nxgrav, int nygrav, int ngrav, float **gravpos, float *gz_mod, int NZGRAV, int ntr_loc, 
         float **Ws, float **Wr, int hin, int *DTINV_help, MPI_Request * req_send, MPI_Request * req_rec);

void stf_sh(struct waveSH *waveSH, struct waveSH_PML *waveSH_PML, struct matSH *matSH, struct fwiSH *fwiSH, struct mpiPSV *mpiPSV, struct seisSH *seisSH, 
             struct seisSHfwi *seisSHfwi, struct acq *acq, float *hc, int ishot, int nshots, int nsrc_loc, int nsrc, int ns, int ntr, int ntr_glob, int iter, float **Ws, 
             float **Wr, int hin, int *DTINV_help, MPI_Request * req_send, MPI_Request * req_rec);

void store_LBFGS_SH(float ** taper_coeff, int nsrc, float ** srcpos, int ** recpos, int ntr_glob, int iter, float ** waveconv_u, float ** gradp_u, float ** waveconv_rho, 
		    float ** gradp_rho, float * y_LBFGS, float * s_LBFGS, float * q_LBFGS, float ** pu, float ** prho, int nxnyi, int LBFGS_pointer, int NLBFGS, int NLBFGS_vec);

void store_LBFGS_SH_visc(float ** taper_coeff, int nsrc, float ** srcpos, int ** recpos, int ntr_glob, int iter, float ** waveconv_u, float ** gradp_u, float ** waveconv_rho, 
                    float ** gradp_rho, float ** waveconv_ts, float ** gradp_ts, float * y_LBFGS, float * s_LBFGS, float * q_LBFGS, float ** pu, float ** prho, float **ptaus, 
		    int nxnyi, int LBFGS_pointer, int NLBFGS, int NLBFGS_vec);

void store_PCG_SH(float * PCG_old, float ** waveconv_u, float ** waveconv_rho);

void store_PCG_SH_visc(float * PCG_old, float ** waveconv_u, float ** waveconv_rho, float ** waveconv_ts);

void store_pseudo_hess_SH(struct fwiSH *fwiSH);

void surface_elastic_SH_velocity(float **vz, int nx, int half_order);

void surface_elastic_SH_stress(float **syz, int nx, int half_order);

void surface_elastic_SH_velocity_adjoint(
        float **bar_vz, int nx, int half_order);

void surface_elastic_SH_stress_adjoint(
        float **bar_syz, int nx, int half_order);

/* SH-TOPO-FS-01: staircase free surface from a soil mask
 * (docs/sh_topo_fs_01_contract.md); every function is inactive with
 * SH_TOPO_FS = 0. */
struct sh_topo_fs_plan;
const struct sh_topo_fs_plan *sh_topo_fs_prepare(void);
void sh_topo_fs_check_points(float **srcpos_loc, int nsrc_loc, int **recpos_loc, int ntr);
int sh_topo_fs_is_air(int i, int j);
/* The forward hooks are weak, as the SH-CUDA-01 hooks above: unit harnesses
 * that link src/SH/sh_visc.c without sh_topo_fs.c keep the step unchanged
 * (there record 200 cannot be read either).  The program always links
 * sh_topo_fs.c (src/Makefile). */
void sh_topo_fs_velocity(float **vz) __attribute__((weak));
void sh_topo_fs_stress(float **sxz, float **syz) __attribute__((weak));
void sh_topo_fs_check_shot(int mode, float **srcpos_loc, int nsrc_loc,
        int **recpos_loc, int ntr) __attribute__((weak));
static inline void sh_topo_fs_velocity_hook(float **vz) {
   if (sh_topo_fs_velocity) sh_topo_fs_velocity(vz);
}
static inline void sh_topo_fs_stress_hook(float **sxz, float **syz) {
   if (sh_topo_fs_stress) sh_topo_fs_stress(sxz, syz);
}
static inline void sh_topo_fs_check_shot_hook(int mode, float **srcpos_loc,
        int nsrc_loc, int **recpos_loc, int ntr) {
   if (sh_topo_fs_check_shot) sh_topo_fs_check_shot(mode, srcpos_loc, nsrc_loc, recpos_loc, ntr);
}
int sh_topo_fs_velocity_adjoint(float **bar_vz, int nx, int ny, int fdorder);
int sh_topo_fs_stress_adjoint(float **bar_sxz, float **bar_syz, int nx, int ny, int fdorder);
/* stage 3b: the plan lists for the CUDA path (include/denise_cuda_sh.h);
 * 0 when the switch is off, 1 when filled */
struct dsh_topo;
int sh_topo_fs_lists(struct dsh_topo *lists);

void update_s_elastic_PML_SH(int nx1, int nx2, int ny1, int ny2,
	float ** vz, float **  uz, float **  uzx, float **   syz, float **   sxz,
	float ** ujp, float ** uip, float **rho, float *hc, int infoout,
        float * K_x, float * a_x, float * b_x, float * K_x_half, float * a_x_half, float * b_x_half,
        float * K_y, float * a_y, float * b_y, float * K_y_half, float * a_y_half, float * b_y_half,
        float ** psi_vzx, float ** psi_vzy, int mode);

void update_s_visc_PML_SH(int nx1, int nx2, int ny1, int ny2,
	float ** vz, float **  uz, float **  uzx, float **   syz, float **   sxz,
	float ** ujp, float ** uip, float **rho, float *hc, int infoout,
	float ***r, float ***p, float ***q, float **fipjp, float **f, float **g, float *bip, float *bjm, 
	float *cip, float *cjm, float ***d, float ***e, float ***dip, 
        float * K_x, float * a_x, float * b_x, float * K_x_half, float * a_x_half, float * b_x_half,
        float * K_y, float * a_y, float * b_y, float * K_y_half, float * a_y_half, float * b_y_half,
        float ** psi_vzx, float ** psi_vzy, struct fwiSH *fwiSH, int mode);

void update_v_PML_SH(int nx1, int nx2, int ny1, int ny2, int nt,
	float **  vz, float **  vzp1, float **  vzm1, float **  utty,float ** sxz, float ** syz,
	float  **rho, float **rhoi, float **  srcpos_loc, float ** signals, int nsrc, float ** absorb_coeff,
	float *hc, int infoout,int sw, int exact_elastic_sh_adjoint, float * K_x, float * a_x, float * b_x, float * K_x_half, float * a_x_half,
	float * b_x_half, float * K_y, float * a_y, float * b_y, float * K_y_half, float * a_y_half, 
	float * b_y_half, float ** psi_sxz_x, float ** psi_syz_y);

void zero_denise_elast_SH(int ny1, int ny2, int nx1, int nx2, float ** vz, float ** sxz, float ** syz, float ** vzm1, 
			 float ** vzp1, float ** psi_sxz_x, float ** psi_syz_y, float ** psi_vzx,  float ** psi_vzy);

void zero_denise_visc_SH(int ny1, int ny2, int nx1, int nx2, float ** vz, float ** sxz, float ** syz, float ** vzm1, 
			 float ** vzp1, float ** psi_sxz_x, float ** psi_syz_y, float ** psi_vzx,  float ** psi_vzy, 
                         float ***pr, float ***pp, float ***pq, float ***Rxz, float ***Ryz);

/* ----------------- */
/* General functions */
/* ----------------- */

void mat_inv_3x3(float **A, float **Ainv);

void window_cos(float **win, int npad, int nsrc, float it1, float it2, float it3, float it4);

void catseis(float **data, float **fulldata, int *recswitch, int ntr_glob, MPI_Comm newcomm_nodentr);

int **splitrec(int **recpos,int *ntr_loc, int ntr, int *recswitch);

void absorb(float ** absorb_coeff);

void smooth_model(float ** pinp1, float ** unp1, float ** rho, int iter);

void taper_grad(float ** waveconv, float ** taper_coeff, float **srcpos, int nshots, int **recpos, int ntr, int sws);

void taper_grad_shot(float ** waveconv,float ** taper_coeff, float **srcpos, int nshots, int **recpos, int ntr, int ishot);

void spat_filt(float ** waveconv, int iter, int sws);

void apply_tdfilt(float **section, int ntr, int ns, int order, float fc2, float fc1);

void av_harm(float ** m, float ** mh);

void av_mat(float **  pi, float **  u, 
float **  ppijm, float **  puip, float ** pujm);

void av_mue(float ** u, float ** uipjp, float ** rho);

void av_rho(float **rho, float **rip, float **rjp);

void av_tau(float **taus, float **tausipjp);

float median2d(float **mat, int ny, int nx);

void calc_envelope(float ** datatrace, float ** envelope, int ns, int ntr);

void calc_hilbert(float ** datatrace, float ** envelope, int ns, int ntr);

double calc_res(float **sectiondata, float **section, float **sectiondiff, float **sectiondiffold, int ntr, int ns, int LNORM, double L2, int itest, int sws, int swstestshot, int ntr_glob, int **recpos, int **recpos_loc, float **srcpos, int nsrc_glob, int ishot, int iter);
double calc_res_filtered_exact_psv(float **sectiondata, float **section, float **sectiondiff, float **sectiondiffold, int ntr, int ns, int LNORM, double L2, int itest, int sws, int swstestshot, int ntr_glob, int **recpos, int **recpos_loc, float **srcpos, int nsrc_glob, int ishot, int iter);

double calc_res_grav(int ngrav, float *gz_mod, float *gz_res);

float calc_opt_step(double *  L2t, float * epst, int sws);

double calc_energy(float **sectiondata, int ntr, int ns, float energy, int ntr_glob, int **recpos_loc, int nsrc_glob, int ishot);

void checkfd_ssg_elastic(FILE *fp, float ** prho, float ** ppi, float ** pu, float *hc);

void checkfd_ssg_visc(FILE *fp, float ** prho, float ** ppi, float ** pu, float ** ptaus, float ** ptaup, float * peta, float *hc);

void check_mode_phys();

void comm_ini(float ** bufferlef_to_rig, float ** bufferrig_to_lef, 
float ** buffertop_to_bot, float ** bufferbot_to_top, 
MPI_Request *req_send, MPI_Request *req_rec);

void conv_FD(float * temp_TS, float * temp_TS1, float * temp_conv, int ns);

void copy_mat(float ** A, float ** B);

void count_src();

void descent(float ** grad, float ** gradm);

float dotp(float * vec1, float *vec2, int n1, int n2, int sw);

void eprecond(float ** W, float ** vx, float ** vy);

void eprecond1(float ** We, float ** Ws, float ** Wr);

void extend_mod(float  **rho_grav, float  **rho_grav_ext, int nxgrav, int nygrav);

void gauss_filt(float ** waveconv);

void gauss_filt_var(float ** waveconv, float ** vel_mod);

void grav_grad(int ngrav, float **gravpos, float **grad_grav, float *gz_res);

void grav_mod(float  **rho, int ngrav, float **gravpos, float *gz, int NXGRAV, int NYGRAV, int NZGRAV);

void read_back_density(float ** rho_back);

float *holbergcoeff(void);

int householder(int m, int n, float **mat, float *b);

void info(FILE *fp);

void init_grad(float ** A);

void initproc(void);

void interpol(int ni1, int ni2, float **  intvar, int cfgt_check);

void LBFGS(int iter, float * y_LBFGS, float * s_LBFGS, float * rho_LBFGS, float * alpha_LBFGS, float * q_LBFGS, float * r_LBFGS, float * beta_LBFGS, int LBFGS_pointer, int NLBFGS, int NLBFGS_vec);
           
double LU_decomp(double  **A, double *x, double *b,int n);

float maximum_m(float **mat, int nx, int ny);

void median_model(float ** waveconv, int filt_size);

void median_src(float ** waveconv,float ** taper_coeff, float **srcpos, int nshots, int **recpos, int ntr, int iter, int sws);

float minimum_m(float **mat, int nx, int ny);

void model(float  **  rho, float **  pi, float **  u, float **  taus, float **  taup, float *  eta);

void model_elastic(float  **  rho, float **  pi, float **  u);
			  
void merge(int nsnap, int type);

void mergemod(char modfile[STRING_SIZE], int format);

void msource(int nt, float ** sxx, float ** syy, float ** sxy, float **  srcpos_loc, float ** signals, int nsrc, int sw);

void norm(float **waveconv);

void note(FILE *fp);

void  outseis(FILE *fp, FILE *fpdata, int comp, float **section,
int **recpos, int **recpos_loc, int ntr, float ** srcpos_loc,
int nsrc, int ns, int seis_form, int ishot, int sws);

void  outseis_glob(FILE *fp, FILE *fpdata, int comp, float **section,
int **recpos, int **recpos_loc, int ntr, float ** srcpos_loc,
int nsrc, int ns, int seis_form, int ishot, int sws);

void  outseis_vector(FILE *fp, FILE *fpdata, int comp, float *section,
int **recpos, int **recpos_loc, int ntr, float ** srcpos_loc,
int nsrc, int ns, int seis_form, int ishot, int sws);

void  inseis(int comp, float **section, int ntr, int ns, int sws, int iter);

void  taper(float **sectionpdiff, int ntr, int ns);

void  output_source_signal(FILE *fp, float **signals, int ns, int seis_form);

void PCG(float * PCG_new, float * PCG_old, float * PCG_dir, int PCG_class);

void PML_pro(float * d_x, float * K_x, float * alpha_prime_x, float * a_x, float * b_x, 
float * d_x_half, float * K_x_half, float * alpha_prime_x_half, float * a_x_half, float * b_x_half,
float * d_y, float * K_y, float * alpha_prime_y, float * a_y, float * b_y, 
float * d_y_half, float * K_y_half, float * alpha_prime_y_half, float * a_y_half, float * b_y_half);

void psource(int nt, float ** sxx, float ** syy,
float **  srcpos_loc, float ** signals, int nsrc, int sw);

float *rd_sour(int *nts,FILE* fp_source);

void read_density_glob(float ** rho_grav, int sws);

float readdsk(FILE *fp_in, int format);

void read_checkpoint(int nx1, int nx2, int ny1, int ny2,
float **  vx, float ** vy, float ** sxx, float ** syy, float ** sxy);

float **read_grav_pos(int *ngrav);

void read_par(FILE *fp_in);

void read_par_inv(FILE *fp,int nstage,int stagemax);
void read_par_inv_silent(FILE *fp,int nstage,int stagemax);

int **receiver(FILE *fp, int *ntr, int ishot);

void save_checkpoint(int nx1, int nx2, int ny1, int ny2,
float **  vx, float ** vy, float ** sxx, float ** syy, float ** sxy);

void saveseis(FILE *fp, float **sectionvx, float **sectionvy,float **sectionp,
float **sectioncurl, float **sectiondiv, int  **recpos, int  **recpos_loc, 
int ntr, float ** srcpos_loc, int nsrc,int ns, int iter);

void saveseis_glob(FILE *fp, float **sectionvx, float **sectionvy,float **sectionp,
float **sectioncurl, float **sectiondiv, int  **recpos, int  **recpos_loc, 
int ntr, float ** srcpos_loc, int nsrc,int ns, int iter);

void scale_grad(float ** A, float a, float ** B, int n, int m);

void snap(FILE *fp,int nt, int nsnap, float **vx, float **vy, float **sxx,
	float **syy, float **u, float **pi, float *hc);

void snapmerge(int nsnap);

float **sources(int *nsrc);

void solvelin(float  **AA, float *bb, float *x, int e, int method);

void seismo(int lsamp, int ntr, int **recpos, float **sectionvx, 
float **sectionvy, float **sectionp, float **sectioncurl, float **sectiondiv,
float **pvx, float **pvy, float **psxx, float **psyy, float **ppi, float **pu); 

void seismo_ssg(int lsamp, int ntr, int **recpos, float **sectionvx, 
float **sectionvy, float **sectionp, float **sectioncurl, float **sectiondiv,
float **pvx, float **pvy, float **psxx, float **psyy, float **ppi, float **pu,
float **prho, float *hc);

float **splitsrc(float **srcpos,int *nsrc_loc, int nsrc);

float **splitsrc_back(int **recpos,int *nsrc_loc, int nsrc);

void stalta(float **sectionp, int ntr, int nst, float *picked_times, int ishot);

void stf(float **sectionvy_obs, float **sectionvy, int ntr_glob, int ishot, int ns, int iter, int nshots, float **signals, int **recpos, float **srcpos);

void  timedomain_filt(float ** data, float fc, int order, int ntr, int ns, int method);
void  timedomain_filt_vector(float * data, float fc, int order, int ntr, int ns, int method);

void time_window(float **sectiondata, float * picked_times, int iter, int ntr_glob, int **recpos_loc, int ntr, int ns, int ishot);

void time_window_stf(float **sectiondata, int iter, int ntr_glob, int ns, int ishot);

void tripd(float *d, float *e, float *b, int n);

float ** wavelet(float ** srcpos_loc, int nsrc, int ishot);

float ** wavelet_stf(int nsrc, int ishot, float ** signals_stf);

void  wavelet_su(int comp, float **section, int ntr, int ns, int nsrc_loc, float ** srcpos_loc);

void  wavenumber(float ** grad);

void write_par(FILE *fp);

void writedsk(FILE *fp_out, float amp, int format);

void writemod(char modfile[STRING_SIZE], float ** array, int format);

void zero_LBFGS(int NLBFGS, int NLBFGS_vec, float * y_LBFGS, float * s_LBFGS, float * q_LBFGS, float * r_LBFGS, 
                 float * alpha_LBFGS, float * beta_LBFGS, float * rho_LBFGS);

void zero_PCG(float * PCG_old, float * PCG_new, float * PCG_dir, int PCG_vec);
		 
void FLnode(float  **  rho, float **  pi, float **  u, float **  taus, float **  taup, float *  eta);

void smooth_grad(float ** waveconv, float ** vel_mod);

void  smooth2(float ** grad);

/* declaration of functions for parser*/

/* declaration of functions for json parser in json_parser.c*/
int read_objects_from_intputfile(FILE *fp, char input_file[STRING_SIZE],char ** varname_list,char ** value_list);

void print_objectlist_screen(FILE *fp, int number_readobject,char ** varname_list,char ** value_list);

int count_occure_charinstring(char stringline[STRING_SIZE], char teststring[]);

void copy_str2str_uptochar(char string_in[STRING_SIZE], char string_out[STRING_SIZE], char teststring[]);

int get_int_from_objectlist(char string_in[STRING_SIZE], int number_readobject, int * int_buffer,
		char ** varname_list,char ** value_list);

int get_float_from_objectlist(char string_in[STRING_SIZE], int number_readobject, float * double_buffer,
		char ** varname_list,char ** value_list);

int get_string_from_objectlist(char string_in[STRING_SIZE], int number_readobject, char string_buffer[STRING_SIZE],
		char ** varname_list,char ** value_list);

int is_string_blankspace(char string_in[STRING_SIZE]);

void remove_blankspaces_around_string(char string_in[STRING_SIZE] );

void add_object_tolist(char string_name[STRING_SIZE],char string_value[STRING_SIZE], int * number_read_object,
		char ** varname_list,char ** value_list );

/* utility functions */
void err(char err_text[]);
void warning(char warn_text[]);
double maximum(float **a, int nx, int ny);
float *vector(int nl, int nh);
int *ivector(int nl, int nh);
double *dvector(int nl, int nh);
float **fmatrix(int nrl, int nrh, int ncl, int nch);
int *ivector(int nl, int nh);

float **matrix(int nrl, int nrh, int ncl, int nch);
int **imatrix(int nrl, int nrh, int ncl, int nch);
float ***f3tensor(int nrl, int nrh, int ncl, int nch,int ndl, int ndh);
void free_vector(float *v, int nl, int nh);
void free_dvector(double *v, int nl, int nh); 
void free_ivector(int *v, int nl, int nh);
void free_matrix(float **m, int nrl, int nrh, int ncl, int nch);
void free_imatrix(int **m, int nrl, int nrh, int ncl, int nch);
void free_f3tensor(float ***t, int nrl, int nrh, int ncl, int nch, int ndl, 
int ndh);
double **dmatrix(int nrl, int nrh, int ncl, int nch);
unsigned short int **usmatrix(int nrl, int nrh, int ncl, int nch);
int ***i3tensor(int nrl, int nrh, int ncl, int nch, int ndl, int ndh);
float ****f4tensor(int nrl, int nrh, int ncl, int nch,
                   int ndl, int ndh, int nvl, int nvh);
void free_dmatrix(double **m, int nrl, int nrh, int ncl, int nch);
void free_usmatrix(unsigned short int **m, int nrl, int nrh, int ncl, int nch);
void free_i3tensor(int ***t, int nrl, int nrh, int ncl, int nch, int ndl, int ndh);
void free_f4tensor(float ****t, int nrl, int nrh, int ncl, int nch,
                   int ndl, int ndh, int nvl, int nvh);
void zero(float *A, int u_max);
void normalize_data(float **data, int ntr, int ns);
