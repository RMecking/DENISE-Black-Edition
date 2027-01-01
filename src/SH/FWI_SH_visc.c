/*
 * Full Waveform Inversion (2D visco-elastic SH problem)  
 *
 * Daniel Koehn
 * Kiel, 12/12/2017
 */

#include <unistd.h>
#include "fd.h"
#include "exact_sh_receivers.h"
#include "exact_sh_data_ops.h"
#include "exact_sh_misfit.h"
#include "fwi_misfit_history.h"
#include "visco_psv_exact_linesearch.h"
#include "visco_sh_exact_bounds.h"

static void exact_sh_require_collective_success(int local_status,
        char *message){
    int local_failure = (local_status != 0);
    int any_failure = 0;

    if(MPI_Allreduce(&local_failure,&any_failure,1,MPI_INT,MPI_MAX,
                     MPI_COMM_WORLD) != MPI_SUCCESS){
        err("Exact SH FWI status reconciliation failed.");
    }
    if(any_failure){
        err(message);
    }
}

/* All ranks test controls in the same order, including every workflow stage.
   An unsupported value on any rank aborts collectively before model I/O. */
static void exact_sh_require_config_int(const char *name, int value,
        int accepted_a, int accepted_b, int stage){
    int local_failure = (value != accepted_a && value != accepted_b);
    int any_failure = 0;
    char message[STRING_SIZE2];
    if(MPI_Allreduce(&local_failure,&any_failure,1,MPI_INT,MPI_MAX,
                     MPI_COMM_WORLD) != MPI_SUCCESS)
        err("Exact SH configuration reconciliation failed.");
    if(any_failure){
        if(strcmp(name,"GRAD_METHOD")==0)
            snprintf(message,sizeof(message),
                     "Exact viscoelastic SH FWI currently supports GRAD_METHOD == 0 only. Configured GRAD_METHOD=%d.",
                     value);
        else if(accepted_a==accepted_b)
            snprintf(message,sizeof(message),
                     "Exact viscoelastic SH FWI: %s=%d at stage %d; required value: %d.",
                     name,value,stage,accepted_a);
        else
            snprintf(message,sizeof(message),
                     "Exact viscoelastic SH FWI: %s=%d at stage %d; supported values: %d or %d.",
                     name,value,stage,accepted_a,accepted_b);
        err(message);
    }
}

static void exact_sh_require_config_float(const char *name, float value,
        float accepted, int stage){
    int local_failure = (value != accepted);
    int any_failure = 0;
    char message[STRING_SIZE2];
    if(MPI_Allreduce(&local_failure,&any_failure,1,MPI_INT,MPI_MAX,
                     MPI_COMM_WORLD) != MPI_SUCCESS)
        err("Exact SH configuration reconciliation failed.");
    if(any_failure){
        snprintf(message,sizeof(message),
                 "Exact viscoelastic SH FWI: %s=%g at stage %d; required value: %g.",
                 name,(double)value,stage,(double)accepted);
        err(message);
    }
}

/* SH-OPT-SCALE-01 diagnostics: merged FP32 file
   <INV_MODELFILE>_stage_<s>_it_<k>.<suffix>, same pattern as
   model_it_out_SH_visc (per-rank parts are removed after merging). */
static void exact_sh_write_diag_field(float **field, const char *suffix,
        int stage, int iteration){
    extern int POS[3], MYID;
    extern char INV_MODELFILE[STRING_SIZE];
    char modfile[STRING_SIZE2];
    snprintf(modfile,sizeof(modfile),"%s_stage_%d_it_%d.%s",
             INV_MODELFILE,stage,iteration,suffix);
    /* SH-K8: every shot group holds the same fields; group 0 writes them. */
    if (visco_sh_exact_group_index()!=0) return;
    writemod(modfile,field,3);
    MPI_Barrier(denise_sh_group_comm());
    if (MYID==0) mergemod(modfile,3);
    MPI_Barrier(denise_sh_group_comm());
    snprintf(modfile,sizeof(modfile),"%s_stage_%d_it_%d.%s.%i.%i",
             INV_MODELFILE,stage,iteration,suffix,POS[1],POS[2]);
    remove(modfile);
}

/* FWI-OBJECTIVE-ONLY-01 (docs/sh_objective_only_01_contract.md): output file
   <MISFIT_LOG_FILE>.objective, written by MYID 0.  With shots==NULL the file
   is created with its header, otherwise the rows of one stage are appended,
   so that finished stages survive a later abort.  Returns 0 on success. */
static int exact_sh_write_objective(const double *shots, int nshots,
        double sum, int stage){
    extern char MISFIT_LOG_FILE[STRING_SIZE];
    extern int TIME_FILT, LNORM;
    extern float FC_START, FC_END;
    char name[STRING_SIZE2];
    double fc_low=TIME_FILT ? (double)FC_START : 0.0;
    double fc_high=TIME_FILT ? (double)FC_END : 0.0;
    FILE *fp;
    int k, failed=0;
    snprintf(name,sizeof(name),"%s.objective",MISFIT_LOG_FILE);
    fp=fopen(name,shots==NULL ? "w" : "a");
    if(fp==NULL) return -1;
    if(shots==NULL){
        failed=fprintf(fp,"# DENISE SH objective only, format 1\n"
                "# stage fc_low_Hz fc_high_Hz lnorm shot objective\n")<0;
    } else {
        for(k=0;k<nshots;k++)
            failed|=fprintf(fp,"%d %g %g %d %d %.17g\n",stage,fc_low,fc_high,
                    LNORM,k+1,shots[k])<0;
        failed|=fprintf(fp,"%d %g %g %d sum %.17g\n",stage,fc_low,fc_high,
                LNORM,sum)<0;
    }
    failed|=(fclose(fp)!=0);
    return failed ? -1 : 0;
}

/* SH-SCHRANKEN-01 (docs/sh_schranken_01_contract.md 6): named end of a stage
   without an accepted step.  With record 137 = 0 the run ends here. */
static void exact_sh_bounds_stage_end(int stage, int iteration, int state,
        int subcase, int trials, int forwards){
    extern int MYID, OPT_LS_FAIL_NEXT_STAGE;
    char message[2*STRING_SIZE2];
    if(MYID==0){
        printf("Exact SH stage end: stage %d iteration %d state %s subcase %s trials %d forwards %d\n",
               stage,iteration,visco_psv_exact_stage_state_name(state),
               visco_psv_exact_stop_name(subcase),trials,forwards);
        fflush(stdout);
    }
    snprintf(message,sizeof(message),
             "Exact viscoelastic SH FWI: stage %d ended in iteration %d as %s (%s): there is no acceptable step "
             "under the Vs bounds (OPT_BOUNDS = 1). OPT_LS_FAIL_NEXT_STAGE (record 137) = 1 ends only the stage.",
             stage,iteration,visco_psv_exact_stage_state_name(state),
             visco_psv_exact_stop_name(subcase));
    exact_sh_require_collective_success(
            !visco_psv_exact_stage_continues(state,OPT_LS_FAIL_NEXT_STAGE),message);
}

/* Names the model file written at the end of a stage, the one of the last
 * iteration in MISFIT_LOG_FILE.  Only for an end by PRO or ITERMAX; a stage that
 * ends without an accepted step writes _stage_<n> without this line.
 * tools/denise_compare reads this line. */
static void exact_sh_report_stage_model(int stage, int iteration){
    extern char INV_MODELFILE[STRING_SIZE];
    extern int INV_MOD_OUT, MYID;
    if(MYID!=0 || (INV_MOD_OUT!=0 && INV_MOD_OUT!=1)) return;
    printf("Model at the stage end: stage %d iteration %d file %s_stage_%d",
           stage,iteration,INV_MODELFILE,stage);
    if(INV_MOD_OUT==1) printf("_it_%d",iteration);
    printf("\n");
    fflush(stdout);
}

/* One line per stage; LINESEARCH_FAILED in any stage makes the run fail. */
static void exact_sh_bounds_stage_summary(const int *states,
        const int *subcases, int stages){
    extern int MYID;
    char message[2*STRING_SIZE2];
    int k, failed=0;
    for(k=0;k<stages;k++){
        if(visco_psv_exact_stage_is_failure(states[k])) failed++;
        if(MYID==0)
            printf("Exact SH stage summary: stage %d state %s subcase %s\n",k+1,
                   visco_psv_exact_stage_state_name(states[k]),
                   visco_psv_exact_stop_name(subcases[k]));
    }
    if(MYID==0) fflush(stdout);
    snprintf(message,sizeof(message),
             "Exact viscoelastic SH FWI: %d of %d stages ended in LINESEARCH_FAILED (OPT_LS_FAIL_NEXT_STAGE = 1); "
             "the last accepted model of each of these stages is written, but the run is not successful.",failed,stages);
    exact_sh_require_collective_success(failed,message);
}

static void exact_sh_free_material(struct matSH *material, int nd,
        int nx, int ny, int mechanisms){
    free_matrix(material->prho,-nd+1,ny+nd,-nd+1,nx+nd);
    free_matrix(material->prhoi,-nd+1,ny+nd,-nd+1,nx+nd);
    free_matrix(material->puip,-nd+1,ny+nd,-nd+1,nx+nd);
    free_matrix(material->pujp,-nd+1,ny+nd,-nd+1,nx+nd);
    free_matrix(material->pu,-nd+1,ny+nd,-nd+1,nx+nd);
    free_matrix(material->puipjp,-nd+1,ny+nd,-nd+1,nx+nd);
    free_matrix(material->pqs,-nd+1,ny+nd,-nd+1,nx+nd);
    free_matrix(material->ptaus,-nd+1,ny+nd,-nd+1,nx+nd);
    free_matrix(material->ptausipjp,-nd+1,ny+nd,-nd+1,nx+nd);
    free_matrix(material->fipjp,-nd+1,ny+nd,-nd+1,nx+nd);
    free_matrix(material->f,-nd+1,ny+nd,-nd+1,nx+nd);
    free_matrix(material->g,-nd+1,ny+nd,-nd+1,nx+nd);
    free_vector(material->peta,1,mechanisms);
    free_vector(material->etaip,1,mechanisms);
    free_vector(material->etajm,1,mechanisms);
    free_vector(material->bip,1,mechanisms);
    free_vector(material->bjm,1,mechanisms);
    free_vector(material->cip,1,mechanisms);
    free_vector(material->cjm,1,mechanisms);
    free_f3tensor(material->dip,-nd+1,ny+nd,-nd+1,nx+nd,1,mechanisms);
    free_f3tensor(material->d,-nd+1,ny+nd,-nd+1,nx+nd,1,mechanisms);
    free_f3tensor(material->e,-nd+1,ny+nd,-nd+1,nx+nd,1,mechanisms);
}

void FWI_SH_visc(){

/* global variables */
/* ---------------- */

/* forward modelling */
extern int MYID, FDORDER, NX, NY, NT, L, READMOD, TIME_FILT, READREC;
extern int NCOLORS;
extern int LOG, SEISMO, FW, NXG, NYG, IENDX, IENDY, NTDTINV, IDXI, IDYI, NXNYI, DTINV;
extern float FC, FC_START, TIME, DT;
extern char LOG_FILE[STRING_SIZE];
extern FILE *FP;

/* gravity modelling/inversion */
extern int GRAVITY, NZGRAV, NGRAVB, GRAV_TYPE;
extern char GRAV_DATA_OUT[STRING_SIZE], GRAV_DATA_IN[STRING_SIZE], GRAV_STAT_POS[STRING_SIZE];
extern float LAM_GRAV, LAM_GRAV_GRAD;

/* full waveform inversion */
extern int GRAD_METHOD, ITERMAX, IDX, IDY, INVMAT1, EPRECOND, LNORM;
extern int GRAD_FORM, QUELLTYPB, MIN_ITER, INV_MOD_OUT, ROWI;
extern int GRAD_FILTER, MODEL_FILTER, TAPER, TRKILL;
extern int SWS_TAPER_GRAD_VERT, SWS_TAPER_GRAD_HOR;
extern int SWS_TAPER_GRAD_SOURCES, SWS_TAPER_CIRCULAR_PER_SHOT;
extern int SWS_TAPER_FILE;
extern int SH_TOPO_FS;
extern int SRTSHAPE, FILTSIZE;          /* SH-MASK source taper */
extern float SRTRADIUS, DH;
extern char TFILE[STRING_SIZE];         /* SH-MASK mask file basename */
extern int RUN_MULTIPLE_SHOTS, NSHOTS;
extern int TESTSHOT_START, TESTSHOT_END, TESTSHOT_INCR;
extern int SPATFILTER, TIMEWIN, INV_STF, N_ORDER, OFFSET_MUTE;
extern float WD_DAMP, WD_DAMP1;         /* SH-SPATFILTER-01 */
extern int NORMALIZE, INV_VS_ITER, INV_RHO_ITER, INV_QS_ITER;
extern int NKK_SCOPE;     /* SH-S4 records 176-177 */
extern float NKK_FLOOR, AGC_HALF_WINDOW, AGC_FLOOR_REL;
extern float SCALERHO, SCALEQS, GAMMA_GRAV;
extern float FC_END, PRO, C_vs, C_rho, C_vs_min, C_rho_min, C_taus_min;
extern float EPS_SCALE, SCALEFAC, VSUPPERLIM, VSLOWERLIM;
extern float RHOUPPERLIM, RHOLOWERLIM, QSUPPERLIM, QSLOWERLIM, *FL;
extern float Q_APPROX_FMIN, Q_APPROX_FMAX, Q_APPROX_DF;
extern int STEPMAX, Q_PARAMETERIZATION_MODE;
extern int OPT_STEP_SCALING, OPT_DIAG_OUT;
extern float OPT_WEIGHT_PRIMARY, OPT_WEIGHT_RHO, OPT_WEIGHT_Q;
extern int OPT_PRECOND, OPT_ALPHA_ADAPT;
extern float OPT_PRECOND_EPS, OPT_ALPHA_ADAPT_FACTOR;
extern int OPT_LBFGS, OPT_LBFGS_M;
extern int OPT_BOUNDS;              /* PSV-P-2b record 136 */
extern int OPT_LS_FAIL_NEXT_STAGE;  /* PSV-P-2c record 137 */
/* SH-PRECOND-TOPO-01 records 138-145 */
extern int OPT_PRECOND_REC_TERM, SWS_TAPER_GRAD_RECEIVERS, SWS_TAPER_GRAD_TOPO;
extern float RECTAPER_RADIUS, RECTAPER_FLOOR, TOPOTAPER_LENGTH;
extern float TOPOTAPER_EXP, TOPOTAPER_CLIP;   /* records 144-145 */
extern float STF_LENGTH, EPS_STF;   /* SH-S3 */
extern float OFFSETC_STF, STF_OFFSET_MIN;   /* SH-QUELLSIGNAL-01 records 209-210 */
extern int STF_TRACE_NORM;
extern int QUELLART;
extern char INV_MODELFILE[STRING_SIZE];
extern int POS[3], NPROCX, NPROCY, FREE_SURF, BOUNDARY;
extern char MISFIT_LOG_FILE[STRING_SIZE];
extern char PICKS_FILE[STRING_SIZE];
extern char SH_WINDOWS_FILE[STRING_SIZE2];   /* SH-FENSTER-01 record 208 */
extern float GAMMA, TWLENGTH_MINUS, TWLENGTH_PLUS, OFFSETC;
extern int ORDER;
extern char *FILEINP1;

/* local variables */
int ns, exact_stf_estimated_stages=0;
int nseismograms=0, nd, fdo3, j, i, iter, iter_true;
int buffsize, ntr=0, ntr_loc=0, ntr_glob=0, nsrc=0, ishot=1;

float eps_scale, opteps_vp, opteps_vs, opteps_rho, Vs_max, rho_max, taus_max, Vs_sum, rho_sum, taus_sum;
float Vs_min, rho_min, taus_min, Vs_avg, rho_avg;
char *buff_addr, ext[10];

double time1, time8, time_av_v_update=0.0, time_av_s_update=0.0, time_av_v_exchange=0.0;
double time_av_s_exchange=0.0, time_av_timestep=0.0;
	
double L2sum, *L2t;
	
float * epst1, *hc=NULL;
int * DTINV_help;

MPI_Request *req_send, *req_rec;

/* Variables for exact physical-Q steepest descent. */
int step3=0, exact_status;
int exact_i, exact_j, exact_l;
float **exact_base_primary, **exact_base_rho, **exact_base_q;
float **exact_grad_primary, **exact_grad_rho, **exact_grad_q;
float **exact_step_primary, **exact_step_rho, **exact_step_q;
float **exact_trial_primary, **exact_trial_rho, **exact_trial_q;
float **exact_trial_tau, *exact_peta;
struct q_tau_mapping exact_q_mapping;
struct visco_sh_exact_material_preparation_request exact_material_request;
struct visco_sh_exact_multi_shot_request exact_objective_request;
struct visco_sh_exact_multi_shot_result exact_objective_result;
struct visco_sh_exact_optimizer_boundary exact_optimizer_boundary;
struct visco_sh_exact_step_scaling exact_step_scaling;
float **exact_update_mask=NULL;
float exact_w_primary=0.0f, exact_w_rho=0.0f, exact_w_q=0.0f;
/* SH-PRECOND-01 state (contract docs/sh_precond_01_contract.md). */
struct visco_sh_exact_precond_request exact_precond_request;
float **exact_energy=NULL, **exact_precond=NULL, **exact_receiver_term=NULL;
float **exact_work_primary=NULL, **exact_work_rho=NULL, **exact_work_q=NULL;
struct visco_sh_exact_spatfilter exact_spatfilter;   /* SH-SPATFILTER-01 */
int exact_spatfilter_any=0;
float **exact_spatfilter_mask=NULL;   /* update mask without air (SH_TOPO_FS 1) */
float exact_previous_alpha=0.0f, exact_initial_alpha=0.0f;
double exact_receiver_x_min=0.0, exact_receiver_x_max=0.0;
/* SH-LBFGS-01: limited-memory BFGS direction. */
struct visco_sh_exact_lbfgs exact_lbfgs;
struct visco_sh_exact_lbfgs_request exact_lbfgs_request;
struct visco_sh_exact_lbfgs_report exact_lbfgs_report;
double exact_lbfgs_sigma[3];
static const char *exact_lbfgs_action_names[4]={"sd_empty","sd_reset","sd_fallback","lbfgs"};
static const char *exact_lbfgs_pair_names[3]={"none","stored","skipped"};
int exact_receiver_extent_valid=0, exact_k;
/* SH-MASK: update mask from file and source taper (metric factor). */
float **exact_taper=NULL;
float **exact_mask_base[3], **exact_mask_trial[3];
struct visco_sh_exact_mask_report exact_mask_report;
int exact_mask_active=0;
/* SH-PRECOND-TOPO-01: receiver taper (B) and topography taper (C). */
float **exact_rec_taper=NULL, **exact_topo_taper=NULL, **exact_topo_gain=NULL;
struct visco_sh_exact_mask_report exact_topo_report;
double exact_rec_taper_share=-1.0, exact_topo_taper_share=-1.0;
int exact_rterm_written=0;
struct visco_sh_exact_trial_state_request exact_trial_state;
struct visco_sh_exact_trial_objective_request exact_trial_objective;
struct visco_sh_exact_line_search_request exact_line_search;
struct visco_sh_exact_line_search_result exact_line_search_result;
struct matSH exact_trial_material;
/* SH-SCHRANKEN-01: projected Vs bounds, OPT_BOUNDS 1. */
struct visco_sh_exact_bounds exact_bounds;
struct visco_sh_exact_bounds_counts exact_bounds_counts;
struct visco_sh_exact_bounds_search_request exact_bounds_search;
struct visco_sh_exact_bounds_search_result exact_bounds_result;
int *exact_stage_states=NULL, *exact_stage_subcases=NULL;
long exact_bounds_at[2];

/* parameters for FWI-workflow */
int stagemax=0, nstage, min_stagemax, max_stagemax;
struct visco_sh_agc agc={0};
int exact_ncc_stages=0;   /* SH-S4: number of stages with LNORM 5 */

/*vector for abort criterion*/
struct fwi_misfit_history misfit_history;

/* help variable for MIN_ITER */
int min_iter_help=0;

/* parameters for gravity inversion */
float * gz_mod, * gz_res;
float ** gravpos=NULL, ** rho_grav=NULL, ** rho_grav_ext=NULL;
float ** grad_grav=NULL;
int ngrav=0, nxgrav, nygrav;
float L2_grav, FWImax_all, GRAVmax_all;

/* parameters for random number generation */
int ra, ra1;

FILE *FPL2, *FP_stage, *LAMBDA;

/* Validate global exact controls before allocation, model loading, or the
   historical GRAD_FORM assignment could hide an unsupported input value. */
/* SH-K8: G = NCOLORS shot groups (np = G * NPROCX * NPROCY), at most one
   group per shot; a simultaneous-source run (RUN_MULTIPLE_SHOTS = 0) is one
   shot and therefore one group. */
{
    extern int COLOR;
    extern MPI_Comm DOMAIN_COMM;
    int k8_rank=-1, k8_size=0, k8_max=RUN_MULTIPLE_SHOTS ? NSHOTS : 1;
    char k8_message[STRING_SIZE2];
    snprintf(k8_message,sizeof(k8_message),
             "Exact viscoelastic SH FWI: %d shot groups (NCOLORS = np / (NPROCX*NPROCY)) "
             "for %d shot(s); at most one group per shot (RUN_MULTIPLE_SHOTS=%d).",
             NCOLORS,k8_max,RUN_MULTIPLE_SHOTS);
    exact_sh_require_collective_success(NCOLORS<1 || NCOLORS>k8_max,k8_message);
    if(MPI_Comm_rank(DOMAIN_COMM,&k8_rank)!=MPI_SUCCESS ||
       MPI_Comm_size(DOMAIN_COMM,&k8_size)!=MPI_SUCCESS) k8_rank=-1;
    exact_sh_require_collective_success(k8_rank!=COLOR || k8_size!=NCOLORS,
            "Exact viscoelastic SH FWI: inconsistent shot-group communicators "
            "(DOMAIN_COMM rank must equal the group index).");
    exact_sh_require_collective_success(visco_sh_exact_group_count_impl==NULL ||
            visco_sh_exact_round_gather_impl==NULL || visco_sh_exact_shot_comm_impl==NULL ||
            visco_sh_exact_group_count()!=NCOLORS,
            "Exact viscoelastic SH FWI: shot-group support is not linked "
            "(src/SH/visco_sh_exact_shot_groups.c).");
}
exact_sh_require_config_int("GRAD_METHOD",GRAD_METHOD,0,0,0);
exact_sh_require_config_int("GRAD_FORM",GRAD_FORM,2,2,0);
exact_sh_require_config_int("DTINV",DTINV,1,1,0);
exact_sh_require_config_int("GRAD_FILTER",GRAD_FILTER,0,0,0);
exact_sh_require_config_int("MODEL_FILTER",MODEL_FILTER,0,0,0);
exact_sh_require_config_int("TAPER",TAPER,0,0,0);
exact_sh_require_config_int("TRKILL",TRKILL,0,0,0);
exact_sh_require_config_int("SEISMO",SEISMO,1,1,0);
exact_sh_require_config_int("QUELLTYPB",QUELLTYPB,2,2,0);
exact_sh_require_config_int("READREC",READREC,1,2,0);
exact_sh_require_config_int("RUN_MULTIPLE_SHOTS",RUN_MULTIPLE_SHOTS,
        NSHOTS>1 ? 1 : 0,1,0);
exact_sh_require_config_int("TESTSHOT_START",TESTSHOT_START,1,1,0);
exact_sh_require_config_int("TESTSHOT_END",TESTSHOT_END,NSHOTS,NSHOTS,0);
exact_sh_require_config_int("TESTSHOT_INCR",TESTSHOT_INCR,1,1,0);
exact_sh_require_config_int("SWS_TAPER_GRAD_VERT",SWS_TAPER_GRAD_VERT,0,0,0);
exact_sh_require_config_int("SWS_TAPER_GRAD_HOR",SWS_TAPER_GRAD_HOR,0,0,0);
/* SH-MASK: source taper (record 73) and mask file (record 78) are admitted;
   their further checks follow the OPT_STEP_SCALING checks below. */
exact_sh_require_config_int("SWS_TAPER_GRAD_SOURCES",SWS_TAPER_GRAD_SOURCES,0,1,0);
exact_sh_require_config_int("SWS_TAPER_CIRCULAR_PER_SHOT",SWS_TAPER_CIRCULAR_PER_SHOT,0,0,0);
exact_sh_require_config_int("SWS_TAPER_FILE",SWS_TAPER_FILE,0,1,0);
exact_sh_require_collective_success(L<1,
        "Exact viscoelastic SH FWI requires L >= 1 relaxation mechanism.");
exact_sh_require_config_int("Q_PARAMETERIZATION_MODE",Q_PARAMETERIZATION_MODE,
        Q_PARAMETERIZATION_PHYSICAL,Q_PARAMETERIZATION_PHYSICAL,0);
exact_sh_require_config_int("INVMAT1",INVMAT1,1,3,0);
exact_sh_require_config_int("READMOD",READMOD,1,1,0);
exact_sh_require_config_int("GRAVITY",GRAVITY,0,0,0);
/* SH-OPT-SCALE-01 controls (records 123-127). Mode 0 keeps the d4693e1
   identity direction and requires default weights. */
exact_sh_require_collective_success(
        OPT_STEP_SCALING<0 || OPT_STEP_SCALING>2,
        "Exact viscoelastic SH FWI: OPT_STEP_SCALING must be 0, 1 or 2.");
exact_sh_require_config_int("OPT_DIAG_OUT",OPT_DIAG_OUT,0,1,0);
if(OPT_STEP_SCALING==0){
    exact_sh_require_config_float("OPT_WEIGHT_PRIMARY",OPT_WEIGHT_PRIMARY,1.0f,0);
    exact_sh_require_config_float("OPT_WEIGHT_RHO",OPT_WEIGHT_RHO,1.0f,0);
    exact_sh_require_config_float("OPT_WEIGHT_Q",OPT_WEIGHT_Q,1.0f,0);
} else {
    exact_sh_require_collective_success(
            !isfinite(OPT_WEIGHT_PRIMARY) || OPT_WEIGHT_PRIMARY<0.0f ||
            !isfinite(OPT_WEIGHT_RHO) || OPT_WEIGHT_RHO<0.0f ||
            !isfinite(OPT_WEIGHT_Q) || OPT_WEIGHT_Q<0.0f ||
            (OPT_WEIGHT_PRIMARY==0.0f && OPT_WEIGHT_RHO==0.0f &&
             OPT_WEIGHT_Q==0.0f),
            "Exact viscoelastic SH FWI: OPT_WEIGHT_* must be finite, >= 0 and not all zero.");
}
/* SH-PRECOND-01 controls (records 128-131). */
exact_sh_require_collective_success(
        OPT_PRECOND<0 || OPT_PRECOND>2,
        "Exact viscoelastic SH FWI: OPT_PRECOND must be 0, 1 or 2.");
exact_sh_require_collective_success(
        OPT_PRECOND>0 && OPT_STEP_SCALING==0,
        "Exact viscoelastic SH FWI: OPT_PRECOND requires OPT_STEP_SCALING 1 or 2.");
exact_sh_require_collective_success(
        !isfinite(OPT_PRECOND_EPS) || OPT_PRECOND_EPS<=0.0f || OPT_PRECOND_EPS>1.0f,
        "Exact viscoelastic SH FWI: OPT_PRECOND_EPS must be finite, > 0 and <= 1.");
exact_sh_require_config_int("OPT_ALPHA_ADAPT",OPT_ALPHA_ADAPT,0,1,0);
/* SH-MASK controls: both act on the cell mask of OPT_STEP_SCALING 1/2. */
exact_mask_active=(SWS_TAPER_FILE==1 || SWS_TAPER_GRAD_SOURCES==1);
exact_sh_require_collective_success(
        exact_mask_active && OPT_STEP_SCALING==0,
        "Exact viscoelastic SH FWI: SWS_TAPER_FILE and SWS_TAPER_GRAD_SOURCES require OPT_STEP_SCALING 1 or 2.");
if(SWS_TAPER_GRAD_SOURCES==1){
    exact_sh_require_config_int("SRTSHAPE",SRTSHAPE,3,3,0);
    exact_sh_require_collective_success(
            !isfinite(SRTRADIUS) || SRTRADIUS<DH,
            "Exact viscoelastic SH FWI: SRTRADIUS must be finite and >= DH.");
    exact_sh_require_collective_success(FILTSIZE<0,
            "Exact viscoelastic SH FWI: FILTSIZE must be >= 0.");
}
/* SH-PRECOND-TOPO-01 controls (records 138-145); parameters of a switch
   that is off are not validated. */
exact_sh_require_config_int("OPT_PRECOND_REC_TERM",OPT_PRECOND_REC_TERM,0,1,0);
exact_sh_require_config_int("SWS_TAPER_GRAD_RECEIVERS",SWS_TAPER_GRAD_RECEIVERS,0,1,0);
exact_sh_require_config_int("SWS_TAPER_GRAD_TOPO",SWS_TAPER_GRAD_TOPO,0,1,0);
exact_sh_require_collective_success(
        OPT_PRECOND_REC_TERM==1 && OPT_PRECOND!=2,
        "Exact viscoelastic SH FWI: OPT_PRECOND_REC_TERM = 1 requires OPT_PRECOND = 2.");
exact_sh_require_collective_success(
        (OPT_PRECOND_REC_TERM==1 || SWS_TAPER_GRAD_RECEIVERS==1) && READREC!=1,
        "Exact viscoelastic SH FWI: OPT_PRECOND_REC_TERM and SWS_TAPER_GRAD_RECEIVERS require one receiver file for all shots (READREC = 1).");
exact_sh_require_collective_success(
        (SWS_TAPER_GRAD_RECEIVERS==1 || SWS_TAPER_GRAD_TOPO==1) && OPT_STEP_SCALING==0,
        "Exact viscoelastic SH FWI: SWS_TAPER_GRAD_RECEIVERS and SWS_TAPER_GRAD_TOPO require OPT_STEP_SCALING 1 or 2.");
if(SWS_TAPER_GRAD_RECEIVERS==1){
    exact_sh_require_collective_success(
            !isfinite(RECTAPER_RADIUS) || RECTAPER_RADIUS<DH,
            "Exact viscoelastic SH FWI: RECTAPER_RADIUS must be finite and >= DH.");
}
if(SWS_TAPER_GRAD_TOPO==1){
    exact_sh_require_collective_success(
            !isfinite(TOPOTAPER_LENGTH) || TOPOTAPER_LENGTH<DH,
            "Exact viscoelastic SH FWI: TOPOTAPER_LENGTH must be finite and >= DH.");
}
exact_sh_require_collective_success(
        TOPOTAPER_EXP!=0.0f && SWS_TAPER_GRAD_TOPO!=1,
        "Exact viscoelastic SH FWI: TOPOTAPER_EXP != 0 requires SWS_TAPER_GRAD_TOPO = 1.");
if(TOPOTAPER_EXP!=0.0f){
    exact_sh_require_collective_success(
            !isfinite(TOPOTAPER_EXP) || !(TOPOTAPER_EXP>0.0f),
            "Exact viscoelastic SH FWI: TOPOTAPER_EXP must be finite and > 0 (0 = no depth gain).");
    exact_sh_require_collective_success(
            !isfinite(TOPOTAPER_CLIP) || !(TOPOTAPER_CLIP>=TOPOTAPER_LENGTH),
            "Exact viscoelastic SH FWI: TOPOTAPER_CLIP must be finite and >= TOPOTAPER_LENGTH.");
}
if(SWS_TAPER_GRAD_RECEIVERS==1 || SWS_TAPER_GRAD_TOPO==1){
    exact_sh_require_collective_success(
            !isfinite(RECTAPER_FLOOR) || !(RECTAPER_FLOOR>0.0f) || !(RECTAPER_FLOOR<1.0f),
            "Exact viscoelastic SH FWI: RECTAPER_FLOOR must be finite, > 0 and < 1.");
    exact_mask_active=1;
}
exact_sh_require_collective_success(
        !isfinite(OPT_ALPHA_ADAPT_FACTOR) || OPT_ALPHA_ADAPT_FACTOR<1.0f,
        "Exact viscoelastic SH FWI: OPT_ALPHA_ADAPT_FACTOR must be finite and >= 1.");
/* SH-LBFGS-01 controls (records 132-133). */
exact_sh_require_config_int("OPT_LBFGS",OPT_LBFGS,0,1,0);
exact_sh_require_collective_success(
        OPT_LBFGS_M<1 || OPT_LBFGS_M>VISCO_SH_EXACT_LBFGS_MAX_MEMORY,
        "Exact viscoelastic SH FWI: OPT_LBFGS_M must be in 1..20.");
exact_sh_require_collective_success(
        OPT_LBFGS==1 && OPT_STEP_SCALING!=1,
        "Exact viscoelastic SH FWI: OPT_LBFGS requires OPT_STEP_SCALING = 1.");
/* SH-SCHRANKEN-01: records 136 and 137 (docs/sh_schranken_01_contract.md 2).
   Without a step (ITERMAX 0) the bounds have no effect. */
exact_sh_require_config_int("OPT_BOUNDS",OPT_BOUNDS,0,1,0);
exact_sh_require_config_int("OPT_LS_FAIL_NEXT_STAGE",OPT_LS_FAIL_NEXT_STAGE,0,1,0);
exact_sh_require_collective_success(
        OPT_LS_FAIL_NEXT_STAGE==1 && OPT_BOUNDS!=1,
        "Exact viscoelastic SH FWI: OPT_LS_FAIL_NEXT_STAGE (record 137) = 1 requires OPT_BOUNDS (record 136) = 1.");
if(OPT_BOUNDS==1 && ITERMAX>0){
    exact_sh_require_collective_success(
            INVMAT1!=1,
            "Exact viscoelastic SH FWI: OPT_BOUNDS = 1 requires INVMAT1 = 1 (the bounds are bounds of Vs).");
    exact_sh_require_collective_success(
            OPT_STEP_SCALING==0,
            "Exact viscoelastic SH FWI: OPT_BOUNDS = 1 requires OPT_STEP_SCALING 1 or 2 (update mask).");
    exact_sh_require_collective_success(
            !isfinite(VSLOWERLIM) || !isfinite(VSUPPERLIM) ||
            !(VSLOWERLIM>0.0f) || !(VSLOWERLIM<VSUPPERLIM),
            "Exact viscoelastic SH FWI: OPT_BOUNDS = 1 requires finite bounds with 0 < VSLOWERLIM < VSUPPERLIM.");
}
exact_sh_require_collective_success(
        OPT_LBFGS==1 && INVMAT1!=1,
        "Exact viscoelastic SH FWI: OPT_LBFGS requires INVMAT1 = 1.");

/* Exact C8c activation currently supports steepest descent only.  Abort
   before loading or changing any model state for unsupported optimizers. */
if(GRAD_METHOD!=0){
    err("Exact viscoelastic SH FWI currently supports GRAD_METHOD == 0 only.");
}
if(L<1){
    err("Exact viscoelastic SH FWI requires at least one relaxation mechanism.");
}
if(Q_PARAMETERIZATION_MODE!=Q_PARAMETERIZATION_PHYSICAL){
    err("Exact viscoelastic SH FWI requires physical-Q parameterization.");
}
if((INVMAT1!=1)&&(INVMAT1!=3)){
    err("Exact viscoelastic SH FWI supports INVMAT1 == 1 or INVMAT1 == 3 only.");
}
if(!READMOD){
    err("Exact viscoelastic SH FWI requires a loaded physical-Q model.");
}
if(GRAVITY!=0){
    err("Exact viscoelastic SH FWI does not yet support coupled gravity inversion.");
}

/* The stage parser owns these variables.  Preflight every stage before the
   first accepted Base can be loaded or changed. */
FP_stage=fopen(FILEINP1,"r");
exact_sh_require_collective_success(FP_stage==NULL,
        "Exact viscoelastic SH FWI cannot open workflow input file.");
while ((i=fgetc(FP_stage)) != EOF)
    if (i=='\n') ++stagemax;
stagemax--;
fclose(FP_stage);
MPI_Allreduce(&stagemax,&min_stagemax,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
MPI_Allreduce(&stagemax,&max_stagemax,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
exact_sh_require_collective_success(stagemax<1 || min_stagemax!=max_stagemax,
        "Exact viscoelastic SH FWI requires the same nonempty workflow on every rank.");
if(SH_WINDOWS_FILE[0]!='\0'){
    /* SH-FENSTER-01: window table, contract sections 2 and 5. */
    char reason[8*STRING_SIZE2];
    exact_status=visco_sh_exact_windows_load(SH_WINDOWS_FILE,stagemax,reason,sizeof(reason));
    exact_sh_require_collective_success(exact_status,reason);
}
for(nstage=1;nstage<=stagemax;nstage++){
    FP_stage=fopen(FILEINP1,"r");
    exact_sh_require_collective_success(FP_stage==NULL,
            "Exact viscoelastic SH FWI cannot reopen workflow input file.");
    read_par_inv_silent(FP_stage,nstage,stagemax);
    {
        char reason[STRING_SIZE2];
        snprintf(reason,sizeof(reason),
                 "Exact viscoelastic SH FWI: LNORM=%d at stage %d; supported values: 2 or 5 "
                 "without stage filter or explicit half-window, also 8 or 16 with "
                 "TIME_FILT=1 or AGC_HALF_WINDOW > 0.",LNORM,nstage);
        exact_sh_require_collective_success(LNORM!=2 && LNORM!=5 &&
                (!exact_sh_agc(LNORM) || (TIME_FILT!=1 && AGC_HALF_WINDOW==0.0f)),reason);
    }
    exact_sh_require_collective_success(
            exact_sh_agc(LNORM) && (INV_STF!=0 && INV_STF!=3),
            "Exact viscoelastic SH FWI: AGC requires INV_STF 0 or 3.");
    exact_sh_require_collective_success(
            LNORM==5 && INV_STF==1,
            "Exact viscoelastic SH FWI: LNORM = 5 (normalized cross-correlation) does not "
            "work with INV_STF = 1 (variable projection needs the L2 objective); use "
            "INV_STF 0 or 3.");
    exact_sh_require_collective_success(
            LNORM==5 && NORMALIZE!=0,
            "Exact viscoelastic SH FWI: LNORM = 5 requires NORMALIZE = 0.");
    if(LNORM==5) exact_ncc_stages++;
    exact_sh_require_config_int("EPRECOND",EPRECOND,0,0,nstage);
    /* SH-S2: TIME_FILT 0/1, TIMEWIN 0/1, OFFSET_MUTE 0/1/2 with valid
     * filter, window and mute parameters (docs/sh_s2_data_operators_contract.md). */
    exact_sh_require_collective_success(!exact_sh_s2_config_valid(),
            "Exact viscoelastic SH FWI: unsupported TIME_FILT/TIMEWIN/OFFSET_MUTE "
            "control or parameter (TIME_FILT 0/1 with ORDER >= 1 and "
            "0 <= FC_low < FC_high < 1/(2 DT); TIMEWIN 0/1 with GAMMA, TWIN-, "
            "TWIN+ >= 0; OFFSET_MUTE 0/1/2 with OFFSETC > 0).");
    if(visco_sh_exact_windows_in_stage(nstage)>0){
        /* SH-FENSTER-01: controls of a stage with windows. */
        char reason[8*STRING_SIZE2];
        exact_status=visco_sh_exact_windows_stage_config(nstage,reason,sizeof(reason));
        exact_sh_require_collective_success(exact_status,reason);
    }
    /* SH-S3: INV_STF 0/1/3 with EPS_STF > 0, OFFSETC_STF >= 0 (only 0 with
     * INV_STF = 1) and a support of N_w >= 1 samples
     * (docs/sh_s3_stf_contract.md). */
    exact_sh_require_collective_success(!visco_sh_exact_stf_config_valid(),
            "Exact viscoelastic SH FWI: unsupported INV_STF control or parameter "
            "(INV_STF 0, 1 or 3; with INV_STF != 0: EPS_STF > 0, NORMALIZE = 0, "
            "STF_LENGTH giving at least one sample, OFFSETC_STF >= 0 and "
            "OFFSETC_STF = 0 with INV_STF = 1).");
    if(visco_sh_exact_stf_selection_on()){
        /* SH-QUELLSIGNAL-01 records 209-210 (docs/sh_quellsignal_01_contract.md). */
        char reason[2*STRING_SIZE2];
        const char *violated=visco_sh_exact_stf_selection_violated();
        snprintf(reason,sizeof(reason),
                 "Exact viscoelastic SH FWI: records 209-210 (STF_TRACE_NORM %d, STF_OFFSET_MIN %g) "
                 "at stage %d (INV_STF %d, OFFSETC_STF %g, LNORM %d): %s.",STF_TRACE_NORM,
                 STF_OFFSET_MIN,nstage,INV_STF,OFFSETC_STF,LNORM,
                 violated!=NULL ? violated : "accepted");
        exact_sh_require_collective_success(violated!=NULL,reason);
        if(INV_STF==3) exact_stf_estimated_stages++;
    }
    exact_sh_require_config_int("N_ORDER",N_ORDER,0,0,nstage);
    {
        /* SH-SPATFILTER-01: SPATFILTER 0, 3 or 4 (docs/sh_spatfilter_01_contract.md). */
        char reason[STRING_SIZE2];
        const char *violated=NULL;
        if(SPATFILTER!=0 && SPATFILTER!=3 && SPATFILTER!=4)
            violated="SPATFILTER must be 0, 3 or 4";
        else if(SPATFILTER!=0 && (!isfinite(WD_DAMP) || !(WD_DAMP>0.0f)))
            violated="WD_DAMP must be finite and > 0";
        else if(SPATFILTER==4 && (!isfinite(WD_DAMP1) || !(WD_DAMP1>0.0f)))
            violated="WD_DAMP1 must be finite and > 0 with SPATFILTER 4";
        else if(SPATFILTER!=0 && (!isfinite(FC_END) || !(FC_END>0.0f)))
            violated="FC_high must be finite and > 0";
        else if(SPATFILTER!=0 && OPT_STEP_SCALING==0)
            violated="OPT_STEP_SCALING must be != 0";
        snprintf(reason,sizeof(reason),
                 "Exact viscoelastic SH FWI: SPATFILTER=%d at stage %d (WD_DAMP %g, WD_DAMP1 %g, "
                 "FC_high %g, OPT_STEP_SCALING %d): %s.",SPATFILTER,nstage,WD_DAMP,WD_DAMP1,
                 FC_END,OPT_STEP_SCALING,violated!=NULL ? violated : "accepted");
        exact_sh_require_collective_success(violated!=NULL,reason);
        if(SPATFILTER!=0) exact_spatfilter_any=1;
    }
    if(OPT_BOUNDS==1 && ITERMAX>0){
        /* SH-SCHRANKEN-01: projection exists for Vs only. */
        char reason[2*STRING_SIZE2];
        snprintf(reason,sizeof(reason),
                 "Exact viscoelastic SH FWI: OPT_BOUNDS = 1 requires density and Q to be inactive, but stage %d "
                 "has OPT_WEIGHT_RHO %g with INV_RHO_ITER %d and OPT_WEIGHT_Q %g with INV_QS_ITER %d "
                 "(inactive: weight 0 or iteration > ITERMAX %d).",nstage,OPT_WEIGHT_RHO,
                 INV_RHO_ITER,OPT_WEIGHT_Q,INV_QS_ITER,ITERMAX);
        exact_sh_require_collective_success(
                (OPT_WEIGHT_RHO!=0.0f && INV_RHO_ITER<=ITERMAX) ||
                (OPT_WEIGHT_Q!=0.0f && INV_QS_ITER<=ITERMAX),reason);
    }
    exact_sh_require_config_int("ROWI",ROWI,0,0,nstage);
    exact_sh_require_config_int("NORMALIZE",NORMALIZE,0,0,nstage);
    if(OPT_STEP_SCALING==0){
    exact_sh_require_config_int("INV_VS_ITER",INV_VS_ITER,0,1,nstage);
    exact_sh_require_config_int("INV_RHO_ITER",INV_RHO_ITER,0,1,nstage);
    exact_sh_require_config_int("INV_QS_ITER",INV_QS_ITER,0,1,nstage);
    } else {
    exact_sh_require_collective_success(
            INV_VS_ITER<0 || INV_RHO_ITER<0 || INV_QS_ITER<0,
            "Exact viscoelastic SH FWI: with OPT_STEP_SCALING, INV_VS_ITER, INV_RHO_ITER and INV_QS_ITER must be >= 0.");
    }
    exact_sh_require_config_float("SCALERHO",SCALERHO,1.0f,nstage);
    exact_sh_require_config_float("SCALEQS",SCALEQS,1.0f,nstage);
    exact_sh_require_config_float("GAMMA_GRAV",GAMMA_GRAV,0.0f,nstage);
}
exact_sh_require_collective_success(
        visco_sh_exact_stf_selection_on() && exact_stf_estimated_stages==0,
        "Exact viscoelastic SH FWI: records 209-210 (STF_TRACE_NORM, STF_OFFSET_MIN) need at least "
        "one stage with INV_STF 3.");
exact_sh_require_collective_success(
        !isfinite(AGC_HALF_WINDOW) || AGC_HALF_WINDOW<0.0f ||
        !isfinite(AGC_FLOOR_REL) || AGC_FLOOR_REL<0.0f,
        "Exact viscoelastic SH FWI: AGC_HALF_WINDOW and AGC_FLOOR_REL must be finite and >= 0.");
/* SH-S4 records 176-177 (read once per run). */
exact_sh_require_collective_success(
        NKK_SCOPE!=0 && NKK_SCOPE!=1,
        "Exact viscoelastic SH FWI: NKK_SCOPE (record 176) must be 0 (per trace) or 1 (per shot).");
exact_sh_require_collective_success(
        !isfinite(NKK_FLOOR) || NKK_FLOOR<0.0f,
        "Exact viscoelastic SH FWI: NKK_FLOOR (record 177) must be finite and >= 0 (0 = built-in 1e-3).");

if (MYID == 0){
   time1=MPI_Wtime();
   clock();
}

/* Open the per-rank log and decompose the grid only after configuration
   validation has succeeded on every rank. */
sprintf(ext,".%i",MYID);
strcat(LOG_FILE,ext);
if ((MYID==0) && (LOG==1)) FP=stdout;
else FP=fopen(LOG_FILE,"w");
fprintf(FP," This is the log-file generated by PE %d \n\n",MYID);
initproc();

NT=iround(TIME/DT); /* number of timesteps */

/* output of parameters to log-file or stdout */
if (MYID==0) write_par(FP);

/* NXG, NYG denote size of the entire (global) grid */
NXG=NX;
NYG=NY;

/* In the following, NX and NY denote size of the local grid ! */
NX = IENDX;
NY = IENDY;

NTDTINV=ceil((float)NT/(float)DTINV);		/* round towards next higher integer value */

/* save every IDXI and IDYI spatial point during the forward modelling */
IDXI=1;
IDYI=1;

NXNYI=(NX/IDXI)*(NY/IDYI);

/* use only every DTINV time sample for the inversion */
DTINV_help=ivector(1,NT);

/* define data structures for PSV problem */
struct waveSH;
struct waveSH_PML;
struct matSH;
struct fwiSH;
struct mpiPSV;
struct seisSH;
struct seisSHfwi;
struct acq;

nd = FDORDER/2 + 1;
fdo3 = 2*nd;
buffsize=2.0*2.0*fdo3*(NX +NY)*sizeof(MPI_FLOAT);

/* allocate buffer for buffering messages */
buff_addr=malloc(buffsize);
if (!buff_addr) err("allocation failure for buffer for MPI_Bsend !");
MPI_Buffer_attach(buff_addr,buffsize);

/* allocation for request and status arrays */
req_send=(MPI_Request *)malloc(REQUEST_COUNT*sizeof(MPI_Request));
req_rec=(MPI_Request *)malloc(REQUEST_COUNT*sizeof(MPI_Request));

/* --------- add different modules here ------------------------ */
ns=NT;	/* in a FWI one has to keep all samples of the forward modeled data
	at the receiver positions to calculate the adjoint sources and to do 
	the backpropagation; look at function saveseis_glob.c to see that every
	NDT sample for the forward modeled wavefield is written to su files*/

if (SEISMO && (READREC!=2)){

   acq.recpos=receiver(FP, &ntr, ishot);
   exact_sh_require_collective_success(
           !exact_sh_global_receivers_valid(acq.recpos, ntr),
           "Invalid global receiver geometry for exact SH FWI.");
   acq.recswitch = ivector(1,ntr);
   acq.recpos_loc = splitrec(acq.recpos,&ntr_loc, ntr, acq.recswitch);
   ntr_glob=ntr;
   if(ntr_glob>=1){
      /* SH-PRECOND-01: global receiver-column extent for mode 2. */
      exact_receiver_x_min=(double)acq.recpos[1][1];
      exact_receiver_x_max=(double)acq.recpos[1][1];
      for(exact_k=2;exact_k<=ntr_glob;exact_k++){
         if((double)acq.recpos[1][exact_k]<exact_receiver_x_min) exact_receiver_x_min=(double)acq.recpos[1][exact_k];
         if((double)acq.recpos[1][exact_k]>exact_receiver_x_max) exact_receiver_x_max=(double)acq.recpos[1][exact_k];
      }
      exact_receiver_extent_valid=1;
   }
   ntr=ntr_loc;
   
}

if(READREC!=2){

   /* Memory for seismic data */
   seisSH.sectionvz = NULL;
   alloc_seisSH(ntr,ns,&seisSH);

   /* Memory for FWI seismic data */ 
   alloc_seisSHfwi(ntr,ntr_glob,ns,&seisSHfwi);
   
   /* Memory for full data seismograms */
   alloc_seisSHfull(&seisSH,ntr_glob);

}

/* memory allocation for abort criterion*/
/* estimate memory requirement of the variables in megabytes*/
	
switch (SEISMO){
case 1 : /* particle velocities only */
	nseismograms=1;	
	break;	
}		

/* calculate memory requirements for PSV forward problem */
mem_fwiPSV(nseismograms,ntr,ns,fdo3,nd,buffsize,ntr_glob);

if(GRAVITY==1 || GRAVITY==2){
  
  if(GRAV_TYPE == 1){
  sprintf(GRAV_DATA_OUT, "./gravity/grav_mod.dat"); /* output file of gravity data */
  sprintf(GRAV_DATA_IN, "./gravity/grav_field.dat");  /* input file of gravity data */
  }
  if(GRAV_TYPE == 2){
  sprintf(GRAV_DATA_OUT, "./gravity/grav_grad_mod.dat"); /* output file of gravity gradient data */
  sprintf(GRAV_DATA_IN, "./gravity/grav_grad_field.dat");  /* input file of gravity gradientdata */
  }
  sprintf(GRAV_STAT_POS, "./gravity/grav_stat.dat"); /* file with station positions for gravity modelling */

  /* size of the extended gravity model */
  nxgrav = NXG + 2*NGRAVB;
  nygrav = NYG + NGRAVB;

}

/* allocate memory for SH forward problem */
alloc_SH(&waveSH,&waveSH_PML);

/* calculate damping coefficients for CPMLs (SH problem)*/
if(FW>0){PML_pro_SH(waveSH_PML.d_x, waveSH_PML.K_x, waveSH_PML.alpha_prime_x, waveSH_PML.a_x, waveSH_PML.b_x, waveSH_PML.d_x_half, waveSH_PML.K_x_half, waveSH_PML.alpha_prime_x_half, waveSH_PML.a_x_half, 
                 waveSH_PML.b_x_half, waveSH_PML.d_y, waveSH_PML.K_y, waveSH_PML.alpha_prime_y, waveSH_PML.a_y, waveSH_PML.b_y, waveSH_PML.d_y_half, waveSH_PML.K_y_half, waveSH_PML.alpha_prime_y_half, 
                 waveSH_PML.a_y_half, waveSH_PML.b_y_half);
}

/* allocate memory for SH material parameters */
alloc_matSH(&matSH);
alloc_matSH(&exact_trial_material);

/* allocate memory for SH FWI parameters */
/* K-5: memory of the exact forward history, checked before any allocation
 * (docs/sh_k5_checkpoint_replay_contract.md).  The need of every process on
 * a node is summed in double precision (no int overflow) and compared with
 * the node's physical memory; the run stops collectively with a pointer to
 * SH_EXACT_SEGMENTS instead of failing or overflowing later. */
if(denise_sh_backend_cuda()){
    /* SH-CUDA-01: the history lives on the CUDA device; its memory plan is
       chosen and checked here, before iteration 1. */
    denise_sh_cuda_history_plan(ntr,1);
} else {
    extern int SH_EXACT_SEGMENTS;
    int k5_segments, k5_local_ranks = 1, k5_fail;
    double k5_need, k5_full, k5_node_need = 0.0, k5_phys, k5_process;
    MPI_Comm k5_node;
    char k5_message[STRING_SIZE2];
    exact_sh_require_collective_success(SH_EXACT_SEGMENTS < -1,
            "Exact viscoelastic SH FWI: SH_EXACT_SEGMENTS (parameter record 135) must be "
            "0 (full storage), -1 (automatic checkpoint/replay) or a segment count > 0.");
    k5_segments = sh_visc_exact_segments(SH_EXACT_SEGMENTS);
    k5_need = sh_visc_exact_history_bytes(k5_segments);
    k5_full = sh_visc_exact_history_bytes(0);
    k5_process = k5_need;
    k5_phys = (double)sysconf(_SC_PHYS_PAGES) * (double)sysconf(_SC_PAGESIZE);
    if(NCOLORS>1){
        /* SH-K8: every process of every group keeps its own history; the
           node sum below covers all groups.  The round exchange adds G + 1
           packed copies of at most four owned fields per process. */
        double k8_round = (double)(NCOLORS+1)*4.0*(double)NX*(double)NY*sizeof(float);
        if(MYID==0){
            printf("Exact SH shot groups: groups %d processes_per_group %d shots %d "
                   "rounds %d round_buffer_GiB_per_process %.3f\n",NCOLORS,NPROCX*NPROCY,
                   NSHOTS,(NSHOTS+NCOLORS-1)/NCOLORS,k8_round/1073741824.0);
        }
        k5_process += k8_round;
    }
    if(MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,0,MPI_INFO_NULL,&k5_node)!=MPI_SUCCESS)
        err("Exact SH history check: node communicator failed.");
    MPI_Allreduce(&k5_process,&k5_node_need,1,MPI_DOUBLE,MPI_SUM,k5_node);
    MPI_Comm_size(k5_node,&k5_local_ranks);
    MPI_Comm_free(&k5_node);
    k5_fail = (k5_phys > 0.0) && (k5_node_need > k5_phys);
    if(MYID==0){
        printf("Exact SH history: SH_EXACT_SEGMENTS %d segments %d history_GiB_per_process %.3f "
               "full_storage_GiB_per_process %.3f node_GiB %.3f physical_GiB %.3f ranks_on_node %d\n",
               SH_EXACT_SEGMENTS,k5_segments,k5_need/1073741824.0,k5_full/1073741824.0,
               k5_node_need/1073741824.0,k5_phys/1073741824.0,k5_local_ranks);
    }
    snprintf(k5_message,sizeof(k5_message),
             "Exact viscoelastic SH FWI: the forward history of the exact gradient needs "
             "%.1f GiB on this node (%.1f GiB physical memory). Set SH_EXACT_SEGMENTS "
             "(parameter record 135) to -1 for automatic checkpoint/replay or to a segment "
             "count > 0.",k5_node_need/1073741824.0,k5_phys/1073741824.0);
    exact_sh_require_collective_success(k5_fail,k5_message);
    sh_visc_use_exact_segments(k5_segments);   /* every exact gradient trajectory */
}
alloc_fwiSH_exact(&fwiSH);   /* K-5: no legacy forward_prop_* history */

/* allocate memory for PSV MPI variables */
alloc_mpiPSV(&mpiPSV);

exact_base_primary = matrix(1,NY,1,NX);
exact_base_rho = matrix(1,NY,1,NX);
exact_base_q = matrix(1,NY,1,NX);
exact_grad_primary = matrix(1,NY,1,NX);
exact_grad_rho = matrix(1,NY,1,NX);
exact_grad_q = matrix(1,NY,1,NX);
exact_step_primary = matrix(1,NY,1,NX);
exact_step_rho = matrix(1,NY,1,NX);
exact_step_q = matrix(1,NY,1,NX);
exact_trial_primary = matrix(1,NY,1,NX);
exact_trial_rho = matrix(1,NY,1,NX);
exact_trial_q = matrix(1,NY,1,NX);
exact_trial_tau = matrix(1,NY,1,NX);
exact_peta = vector(1,L);
if(OPT_STEP_SCALING!=0){
    /* SH-OPT-SCALE-01: CPML cells are excluded from the model update. */
    exact_update_mask = matrix(1,NY,1,NX);
    exact_sh_require_collective_success(
            visco_sh_exact_build_update_mask(exact_update_mask,NX,NY,
                    POS[1],POS[2],NPROCX,NPROCY,FW,FREE_SURF,BOUNDARY),
            "Exact SH update-mask construction failed.");
}
exact_sh_require_collective_success(
        OPT_PRECOND==2 && !(exact_receiver_extent_valid &&
                            exact_receiver_x_min<exact_receiver_x_max),
        "Exact viscoelastic SH FWI: OPT_PRECOND = 2 requires at least two distinct receiver columns.");
if(OPT_PRECOND!=0){
    /* SH-PRECOND-01: forward energy, preconditioner and work fields. */
    exact_energy = matrix(1,NY,1,NX);
    exact_precond = matrix(1,NY,1,NX);
    exact_work_primary = matrix(1,NY,1,NX);
    exact_work_rho = matrix(1,NY,1,NX);
    exact_work_q = matrix(1,NY,1,NX);
    if(OPT_PRECOND==2){
        exact_receiver_term = matrix(1,NY,1,NX);
        if(OPT_PRECOND_REC_TERM==1){
            /* SH-PRECOND-TOPO-01 A: sum over the receivers (exact-PSV form). */
            exact_sh_require_collective_success(
                    visco_sh_exact_build_receiver_sum_term(exact_receiver_term,NX,NY,
                            POS[1],POS[2],acq.recpos,ntr_glob),
                    "Exact SH receiver-sum term construction failed.");
            if(MYID==0){
                printf("Exact SH receiver term: OPT_PRECOND_REC_TERM 1 receivers %d\n",ntr_glob);
            }
        } else {
        exact_sh_require_collective_success(
                visco_sh_exact_build_receiver_line_term(exact_receiver_term,NX,NY,
                        POS[1],POS[2],exact_receiver_x_min,exact_receiver_x_max),
                "Exact SH receiver-line term construction failed.");
        }
    }
}

memset(&exact_spatfilter,0,sizeof(exact_spatfilter));
memset(&exact_lbfgs,0,sizeof(exact_lbfgs));
if(OPT_LBFGS==1){
    /* SH-LBFGS-01: pair storage for OPT_LBFGS_M pairs. */
    exact_sh_require_collective_success(
            visco_sh_exact_lbfgs_init(&exact_lbfgs,NX,NY,OPT_LBFGS_M),
            "Exact SH L-BFGS initialisation failed.");
}

/* memory for source position definition */
acq.srcpos1=fmatrix(1,8,1,1);

/* memory of L2 norm */
L2t = dvector(1,4);
epst1 = vector(1,3);
	
fprintf(FP," ... memory allocation for PE %d was successfull.\n\n", MYID);

/* Holberg coefficients for FD operators*/
hc = holbergcoeff();

MPI_Barrier(MPI_COMM_WORLD);

/* Reading source positions from SOURCE_FILE */
acq.srcpos=sources(&nsrc);

if(SH_WINDOWS_FILE[0]!='\0'){
    /* SH-FENSTER-01: pick and kill files and the windows of every stage on
       every trace, before the first iteration (contract section 5).  The
       workflow rows are read again because OFFSET_MUTE, TIME_FILT and
       OFFSETC_STF belong to the stage. */
    char reason[8*STRING_SIZE2];
    for(nstage=1;nstage<=stagemax;nstage++){
        FP_stage=fopen(FILEINP1,"r");
        exact_sh_require_collective_success(FP_stage==NULL,
                "Exact viscoelastic SH FWI cannot reopen workflow input file.");
        read_par_inv_silent(FP_stage,nstage,stagemax);
        exact_status=visco_sh_exact_windows_prepare(nstage,RUN_MULTIPLE_SHOTS ? nsrc : 1,
                ntr_glob,&acq,reason,sizeof(reason));
        exact_sh_require_collective_success(exact_status,reason);
    }
    exact_sh_require_collective_success(visco_sh_exact_windows_create_reports(),
            "Exact SH windows: the report files <MISFIT_LOG_FILE>.windows and .window_traces cannot be written.");
}

if(SWS_TAPER_FILE==1){
    /* SH-MASK: cells with file value 0 are fixed (AND with the CPML mask).
       The message names the violated condition (smallest status of all ranks). */
    int exact_mask_status, exact_mask_status_all=0;
    const char *exact_mask_reason;
    char exact_mask_message[STRING_SIZE2+2*STRING_SIZE];
    exact_mask_status=visco_sh_exact_apply_mask_file(exact_update_mask,NX,NY,
            POS[1],POS[2],NXG,NYG,TFILE);
    if(MPI_Allreduce(&exact_mask_status,&exact_mask_status_all,1,MPI_INT,MPI_MIN,
                     denise_sh_group_comm())!=MPI_SUCCESS)
        err("Exact SH mask-file reconciliation failed.");
    switch(exact_mask_status_all){
        case -2: exact_mask_reason="a file is missing or cannot be read"; break;
        case -3: exact_mask_reason="a file does not hold exactly NXG x NYG float32 values"; break;
        case -4: exact_mask_reason="a value is not exactly 0 or 1"; break;
        case -5: exact_mask_reason="the _u.bin and _rho.bin files differ"; break;
        case -6: exact_mask_reason="memory allocation failed"; break;
        default: exact_mask_reason="invalid arguments"; break;
    }
    snprintf(exact_mask_message,sizeof(exact_mask_message),
             "Exact viscoelastic SH FWI: SWS_TAPER_FILE = 1, mask files %s_u.bin and %s_rho.bin "
             "rejected: %s (status %d).",TFILE,TFILE,exact_mask_reason,exact_mask_status_all);
    exact_sh_require_collective_success(exact_mask_status_all,exact_mask_message);
    if(SH_TOPO_FS==1){
        /* SH-TOPO-FS-01: the update mask is 0 on every air node. */
        int exact_air_free=0;
        for(exact_j=1;exact_j<=NY;exact_j++)
            for(exact_i=1;exact_i<=NX;exact_i++)
                if(sh_topo_fs_is_air(exact_i,exact_j) && exact_update_mask[exact_j][exact_i]!=0.0f)
                    exact_air_free=1;
        exact_sh_require_collective_success(exact_air_free,
                "Exact viscoelastic SH FWI: SH_TOPO_FS = 1 and SWS_TAPER_FILE = 1, but the update mask is not 0 on every air node of the soil mask.");
    }
}
if(SWS_TAPER_GRAD_TOPO==1){
    /* SH-PRECOND-TOPO-01 C: depth taper below the first free cell of each
       column of the mask after CPML and file mask (before the source taper). */
    exact_topo_taper = matrix(1,NY,1,NX);
    exact_sh_require_collective_success(
            visco_sh_exact_build_topo_taper(exact_topo_taper,exact_update_mask,NX,NY,
                    POS[1],POS[2],NXG,DH,TOPOTAPER_LENGTH,RECTAPER_FLOOR),
            "Exact SH topography-taper construction failed.");
    if(TOPOTAPER_EXP!=0.0f){
        /* C depth gain G, clipped at TOPOTAPER_CLIP; factor of the metric. */
        exact_topo_gain = matrix(1,NY,1,NX);
        exact_sh_require_collective_success(
                visco_sh_exact_build_topo_gain(exact_topo_gain,exact_update_mask,NX,NY,
                        POS[1],POS[2],NXG,DH,TOPOTAPER_LENGTH,TOPOTAPER_EXP,TOPOTAPER_CLIP),
                "Exact SH topography-gain construction failed.");
    }
}
if(SWS_TAPER_GRAD_RECEIVERS==1){
    /* SH-PRECOND-TOPO-01 B: taper around every receiver (floor > 0). */
    exact_sh_require_collective_success(!exact_receiver_extent_valid,
            "Exact viscoelastic SH FWI: SWS_TAPER_GRAD_RECEIVERS = 1 needs receivers.");
    exact_rec_taper = matrix(1,NY,1,NX);
    exact_sh_require_collective_success(
            visco_sh_exact_build_receiver_taper(exact_rec_taper,NX,NY,POS[1],POS[2],
                    DH,acq.recpos,ntr_glob,RECTAPER_RADIUS,RECTAPER_FLOOR),
            "Exact SH receiver-taper construction failed.");
}
if(SWS_TAPER_GRAD_SOURCES==1){
    /* SH-MASK: source taper T (SRTSHAPE 3); cells with T = 0 are fixed. */
    exact_taper = matrix(1,NY,1,NX);
    exact_sh_require_collective_success(
            visco_sh_exact_build_source_taper(exact_taper,exact_update_mask,NX,NY,
                    POS[1],POS[2],DH,acq.srcpos,nsrc,SRTRADIUS,FILTSIZE),
            "Exact SH source-taper construction failed.");
    if(OPT_PRECOND==0){
        /* T is then the whole metric factor of the preconditioned step. */
        exact_work_primary = matrix(1,NY,1,NX);
        exact_work_rho = matrix(1,NY,1,NX);
        exact_work_q = matrix(1,NY,1,NX);
    }
}
if(exact_rec_taper!=NULL || exact_topo_taper!=NULL){
    /* SH-PRECOND-TOPO-01: total taper T = min(source, receiver, topography);
       without the source taper the source factor is 1. */
    if(exact_taper==NULL){
        exact_taper = matrix(1,NY,1,NX);
        for(exact_j=1;exact_j<=NY;exact_j++){
            for(exact_i=1;exact_i<=NX;exact_i++) exact_taper[exact_j][exact_i]=1.0f;
        }
        if(OPT_PRECOND==0){
            exact_work_primary = matrix(1,NY,1,NX);
            exact_work_rho = matrix(1,NY,1,NX);
            exact_work_q = matrix(1,NY,1,NX);
        }
    }
    if(exact_rec_taper!=NULL)
        exact_sh_require_collective_success(
                visco_sh_exact_taper_minimum(exact_taper,exact_rec_taper,NX,NY),
                "Exact SH receiver-taper combination failed.");
    if(exact_topo_taper!=NULL)
        exact_sh_require_collective_success(
                visco_sh_exact_taper_minimum(exact_taper,exact_topo_taper,NX,NY),
                "Exact SH topography-taper combination failed.");
    if(exact_topo_gain!=NULL)
        exact_sh_require_collective_success(
                visco_sh_exact_apply_topo_gain(exact_taper,exact_topo_gain,NX,NY),
                "Exact SH topography-gain product failed.");
}
if(exact_spatfilter_any && exact_work_primary==NULL){
    /* SH-SPATFILTER-01: work fields of the smoothed fallback direction. */
    exact_work_primary = matrix(1,NY,1,NX);
    exact_work_rho = matrix(1,NY,1,NX);
    exact_work_q = matrix(1,NY,1,NX);
}
memset(&exact_bounds,0,sizeof(exact_bounds));
if(OPT_BOUNDS==1 && ITERMAX>0){
    /* SH-SCHRANKEN-01: free cells = update mask (all masks and tapers done)
       without the air nodes of SH_TOPO_FS. */
    exact_sh_require_collective_success(
            visco_sh_exact_bounds_init(&exact_bounds,NX,NY,VSLOWERLIM,VSUPPERLIM,
                    exact_update_mask,SH_TOPO_FS==1 ? sh_topo_fs_is_air : NULL),
            "Exact SH bounds: initialisation failed.");
    exact_stage_states=(int *)calloc((size_t)stagemax,sizeof(int));
    exact_stage_subcases=(int *)calloc((size_t)stagemax,sizeof(int));
    exact_sh_require_collective_success(
            exact_stage_states==NULL || exact_stage_subcases==NULL,
            "Exact SH bounds: memory allocation failed.");
}
if(exact_mask_active){
    double exact_free_local=0.0, exact_free_global=0.0;
    for(exact_j=1;exact_j<=NY;exact_j++){
        for(exact_i=1;exact_i<=NX;exact_i++){
            if(exact_update_mask[exact_j][exact_i]==1.0f) exact_free_local+=1.0;
        }
    }
    exact_sh_require_collective_success(
            MPI_Allreduce(&exact_free_local,&exact_free_global,1,MPI_DOUBLE,
                    MPI_SUM,denise_sh_group_comm())!=MPI_SUCCESS,
            "Exact SH update-mask reduction failed.");
    exact_sh_require_collective_success(exact_free_global<1.0,
            "Exact viscoelastic SH FWI: the update mask leaves no free cell.");
    if(MYID==0){
        printf("Exact SH update mask: SWS_TAPER_FILE %d TFILE %s SWS_TAPER_GRAD_SOURCES %d "
               "SRTSHAPE %d SRTRADIUS %e FILTSIZE %d free_cells %.0f of %d\n",SWS_TAPER_FILE,
               SWS_TAPER_FILE ? TFILE : "-",SWS_TAPER_GRAD_SOURCES,SRTSHAPE,
               (double)SRTRADIUS,FILTSIZE,exact_free_global,NXG*NYG);
        if(exact_rec_taper!=NULL || exact_topo_taper!=NULL)
            printf("Exact SH receiver/topography taper: SWS_TAPER_GRAD_RECEIVERS %d "
                   "RECTAPER_RADIUS %e SWS_TAPER_GRAD_TOPO %d TOPOTAPER_LENGTH %e "
                   "RECTAPER_FLOOR %e TOPOTAPER_EXP %e TOPOTAPER_CLIP %e\n",
                   SWS_TAPER_GRAD_RECEIVERS,(double)RECTAPER_RADIUS,
                   SWS_TAPER_GRAD_TOPO,(double)TOPOTAPER_LENGTH,(double)RECTAPER_FLOOR,
                   (double)TOPOTAPER_EXP,(double)TOPOTAPER_CLIP);
    }
}


/* create model grids */
if (READMOD) readmod_visc_SH(matSH.prho,matSH.pu,matSH.pqs,matSH.ptaus,matSH.peta);
/*else model(matPSV.prho,matPSV.ppi,matPSV.pu,matPSV.ptaus,matPSV.ptaup,matPSV.peta);*/

/* Establish the disjoint authoritative Base state.  Solver Tau and all
   material caches are derived from these primary/rho/physical-Q fields. */
for(exact_j=1;exact_j<=NY;exact_j++){
    for(exact_i=1;exact_i<=NX;exact_i++){
        exact_base_primary[exact_j][exact_i]=matSH.pu[exact_j][exact_i];
        exact_base_rho[exact_j][exact_i]=matSH.prho[exact_j][exact_i];
        exact_base_q[exact_j][exact_i]=matSH.pqs[exact_j][exact_i];
    }
}
for(exact_l=1;exact_l<=L;exact_l++){
    exact_peta[exact_l]=matSH.peta[exact_l];
}
if(OPT_BOUNDS==1 && ITERMAX>0){
    /* SH-SCHRANKEN-01: every free cell starts inside the bounds. */
    struct visco_sh_exact_bounds_outside exact_outside;
    char exact_outside_message[2*STRING_SIZE2];
    exact_sh_require_collective_success(
            visco_sh_exact_bounds_check_start(&exact_bounds,exact_base_primary,
                    POS[1],POS[2],NXG,&exact_outside),
            "Exact SH bounds: check of the start model failed.");
    snprintf(exact_outside_message,sizeof(exact_outside_message),
             "Exact viscoelastic SH FWI: OPT_BOUNDS = 1, but %ld free cells of the start model lie outside "
             "VSLOWERLIM %g .. VSUPPERLIM %g (first: i %d j %d Vs %g). Change the bounds or the start model, or "
             "fix the cells (air, water) with the mask file (SWS_TAPER_FILE = 1).",exact_outside.count,
             VSLOWERLIM,VSUPPERLIM,exact_outside.i,exact_outside.j,exact_outside.value);
    exact_sh_require_collective_success(exact_outside.count!=0,exact_outside_message);
    if(MYID==0){
        printf("Exact SH bounds: OPT_BOUNDS 1 VSLOWERLIM %e VSUPPERLIM %e OPT_LS_FAIL_NEXT_STAGE %d\n",
               VSLOWERLIM,VSUPPERLIM,OPT_LS_FAIL_NEXT_STAGE);
    }
}
init_q_tau_mapping(&exact_q_mapping,Q_PARAMETERIZATION_PHYSICAL,L,FL,
                   Q_APPROX_FMIN,Q_APPROX_FMAX,Q_APPROX_DF);

exact_material_request.primary=exact_base_primary;
exact_material_request.rho=exact_base_rho;
exact_material_request.physical_q=exact_base_q;
exact_material_request.target=&matSH;
exact_material_request.mechanisms=L;
exact_material_request.dt=DT;
exact_material_request.frequencies_hz=FL;
exact_material_request.peta=exact_peta;
exact_status=visco_sh_exact_prepare_visco_material(&exact_material_request);
exact_sh_require_collective_success(exact_status,
        "Exact SH Base material initialization failed.");


/* check if the FD run will be stable and free of numerical dispersion */
checkfd_visc_SH(FP,matSH.prho,matSH.pu,matSH.ptaus,matSH.peta,hc);


if(GRAVITY==1 || GRAVITY==2){
 
  /* read station positions */
  MPI_Barrier(MPI_COMM_WORLD);
  gravpos=read_grav_pos(&ngrav);

  /* define model and residual data vector for gz (z-component of the gravity field) */
  gz_mod = vector(1,ngrav);
  gz_res = vector(1,ngrav);

  /* only forward modelling of gravity data */
  if(GRAVITY==1){

    /* global density model */
    rho_grav =  matrix(1,NYG,1,NXG);
    rho_grav_ext =  matrix(1,nygrav,1,nxgrav);

    read_density_glob(rho_grav,1);
    extend_mod(rho_grav,rho_grav_ext,nxgrav,nygrav);
    grav_mod(rho_grav_ext,ngrav,gravpos,gz_mod,nxgrav,nygrav,NZGRAV);

    free_matrix(rho_grav,1,NYG,1,NXG);
    free_matrix(rho_grav_ext,1,nygrav,1,nxgrav);

  }

  if(GRAVITY==2){
    grad_grav =  matrix(1,NY,1,NX);
  }

} 
      
iter_true=1;

if(ITERMAX==0){
    /* FWI-OBJECTIVE-ONLY-01: zero iterations, the loaded model is evaluated. */
    if(MYID==0){
        printf("Exact SH objective only: ITERMAX 0, no gradient, no line search, "
               "no model update; output %s.objective\n",MISFIT_LOG_FILE);
    }
    exact_sh_require_collective_success(
            MYID==0 ? exact_sh_write_objective(NULL,0,0.0,0) : 0,
            "Exact SH objective only: the output file <MISFIT_LOG_FILE>.objective cannot be written.");
}

/* Begin of FWI-workflow */
for(nstage=1;nstage<=stagemax;nstage++){

/* read workflow input file *.inp */
FP_stage=fopen(FILEINP1,"r");
read_par_inv(FP_stage,nstage,stagemax);
/*fclose(FP_stage);*/

FC=FC_END;

iter=1;
misfit_history = (struct fwi_misfit_history){0};
exact_previous_alpha=0.0f;   /* SH-PRECOND-01: per-stage alpha history */
if(TIME_FILT!=0 || TIMEWIN!=0 || OFFSET_MUTE!=0){
    /* SH-S2: report the stage's data operators; with READREC = 1 the pick
     * files of every shot are read before the stage's first iteration. */
    if(TIMEWIN==1 && READREC==1){
        int exact_s2_shot, exact_s2_status=0;
        float *exact_s2_picks=(float *)malloc((size_t)(ntr_glob+1)*sizeof(float));
        if(exact_s2_picks==NULL) exact_s2_status=-2;
        for(exact_s2_shot=1;exact_s2_status==0 &&
                exact_s2_shot<=(RUN_MULTIPLE_SHOTS ? nsrc : 1);exact_s2_shot++)
            exact_s2_status=visco_sh_exact_read_picks(PICKS_FILE,exact_s2_shot,
                    ntr_glob,exact_s2_picks);
        free(exact_s2_picks);
        exact_sh_require_collective_success(exact_s2_status!=0,
                "Exact viscoelastic SH FWI: TIMEWIN = 1 needs readable pick files "
                "PICKS_FILE<shot>.dat with one value per receiver for every shot.");
    }
    if(MYID==0){
        printf("Exact SH data operators: stage %d TIME_FILT %d FC_low %e FC_high %e "
               "ORDER %d TIMEWIN %d GAMMA %e TWIN- %e TWIN+ %e OFFSET_MUTE %d OFFSETC %e\n",
               nstage,TIME_FILT,FC_START,FC_END,ORDER,TIMEWIN,GAMMA,
               TWLENGTH_MINUS,TWLENGTH_PLUS,OFFSET_MUTE,OFFSETC);
    }
}
/* SH-FENSTER-01: windows of the stage (none without a table). */
exact_sh_require_collective_success(visco_sh_exact_windows_stage_begin(nstage),
        "Exact SH windows: stage start failed.");
/* SH-S3: per-stage source estimation state (eps per shot, O1 signals). */
exact_sh_require_collective_success(
        visco_sh_exact_stf_stage_begin(nstage,RUN_MULTIPLE_SHOTS ? nsrc : 1),
        "Exact SH STF stage start failed.");
if(INV_STF!=0 && MYID==0){
    printf("Exact SH STF: stage %d INV_STF %d STF_LENGTH %e N_w %d EPS_STF %e "
           "(QUELLART %d not used for the source)\n",nstage,INV_STF,
           STF_LENGTH<0.0f ? 0.5f*TIME : STF_LENGTH,visco_sh_exact_stf_nw(),
           EPS_STF,QUELLART);
}
if(exact_sh_agc(LNORM)){
    double seconds=AGC_HALF_WINDOW>0.0f ? AGC_HALF_WINDOW : 2.0/((double)FC_START+FC_END);
    agc.half_samples=(int)fmin(NT-1,fmax(1.0,round(seconds/DT)));
    agc.floor_rel=AGC_FLOOR_REL>0.0f ? AGC_FLOOR_REL : 1.0e-3;
    if(MYID==0)
        printf("Exact SH misfit: stage %d LNORM %d AGC half_samples %d floor %e\n",
               nstage,LNORM,agc.half_samples,agc.floor_rel);
}else if(exact_ncc_stages>0 && MYID==0){
    /* SH-S4: objective of the stage; only printed if a stage uses LNORM 5. */
    printf("Exact SH misfit: stage %d LNORM %d (%s) scope %s floor %e\n",nstage,LNORM,
           LNORM==5 ? "normalized cross-correlation" : "L2",
           NKK_SCOPE==1 ? "shot" : "trace",exact_sh_s4_floor());
}
if(OPT_LBFGS==1){
    /* SH-LBFGS-01: freeze class scales and clear the memory per stage. */
    exact_sh_require_collective_success(
            visco_sh_exact_lbfgs_begin_stage(&exact_lbfgs,exact_base_primary,
                    exact_base_rho,exact_base_q,exact_update_mask),
            "Exact SH L-BFGS stage start failed.");
    visco_sh_exact_lbfgs_get_sigma(&exact_lbfgs,exact_lbfgs_sigma);
    if(MYID==0){
        printf("Exact SH L-BFGS: stage %d sigma %e %e %e\n",nstage,
               exact_lbfgs_sigma[0],exact_lbfgs_sigma[1],exact_lbfgs_sigma[2]);
    }
}
if(SPATFILTER!=0){
    /* SH-SPATFILTER-01: widths frozen from the stage's start model. The cell
       set M is the update mask without the air nodes of SH_TOPO_FS
       (contract 3); without a mask file the update mask holds air cells. */
    float **exact_spatfilter_cells=exact_update_mask;
    if(SH_TOPO_FS==1){
        if(exact_spatfilter_mask==NULL) exact_spatfilter_mask=matrix(1,NY,1,NX);
        for(exact_j=1;exact_j<=NY;exact_j++)
            for(exact_i=1;exact_i<=NX;exact_i++)
                exact_spatfilter_mask[exact_j][exact_i]=sh_topo_fs_is_air(exact_i,exact_j)
                        ? 0.0f : exact_update_mask[exact_j][exact_i];
        exact_spatfilter_cells=exact_spatfilter_mask;
    }
    exact_sh_require_collective_success(
            visco_sh_exact_spatfilter_begin_stage(&exact_spatfilter,SPATFILTER,WD_DAMP,
                    WD_DAMP1,FC_END,DH,INVMAT1,exact_base_primary,exact_base_rho,
                    exact_spatfilter_cells,NX,NY,POS[1],POS[2],NXG,NYG),
            "Exact SH spatial filter stage start failed.");
    if(MYID==0){
        printf("Exact SH spatial filter: stage %d SPATFILTER %d WD_DAMP %e WD_DAMP1 %e "
               "FC_high %e Cbar %e sigma_x %e .. %e cells (%e .. %e m) "
               "sigma_z %e .. %e cells (%e .. %e m)\n",nstage,SPATFILTER,WD_DAMP,
               SPATFILTER==4 ? WD_DAMP1 : WD_DAMP,FC_END,exact_spatfilter.cbar,
               exact_spatfilter.sx_min,exact_spatfilter.sx_max,
               exact_spatfilter.sx_min*DH,exact_spatfilter.sx_max*DH,
               exact_spatfilter.sz_min,exact_spatfilter.sz_max,
               exact_spatfilter.sz_min*DH,exact_spatfilter.sz_max*DH);
    }
} else {
    visco_sh_exact_spatfilter_free(&exact_spatfilter);
}
if(ITERMAX==0){
    /* FWI-OBJECTIVE-ONLY-01: objective of every shot at the loaded model with
       the data operators, source handling and misfit of this stage; the
       evaluation is the one of the line search trials. */
    int exact_only_shots=RUN_MULTIPLE_SHOTS ? nsrc : 1;
    double *exact_only_values=(double *)malloc((size_t)exact_only_shots*sizeof(double));
    char exact_only_message[STRING_SIZE2];
    exact_sh_require_collective_success(exact_only_values==NULL,
            "Exact SH objective only: memory allocation failed.");
    exact_status=visco_sh_exact_prepare_visco_material(&exact_material_request);
    exact_sh_require_collective_success(exact_status,
            "Exact SH Base material preparation failed.");
    memset(&exact_objective_request,0,sizeof(exact_objective_request));
    exact_objective_request.agc=agc;
    exact_objective_request.wave=&waveSH;
    exact_objective_request.pml=&waveSH_PML;
    exact_objective_request.material=&matSH;
    exact_objective_request.fwi=&fwiSH;
    exact_objective_request.mpi=&mpiPSV;
    exact_objective_request.seismogram=&seisSH;
    exact_objective_request.legacy_fwi_seismogram=&seisSHfwi;
    exact_objective_request.acquisition=&acq;
    exact_objective_request.hc=hc;
    exact_objective_request.iter=iter;
    exact_objective_request.nsrc=nsrc;
    exact_objective_request.ns=ns;
    exact_objective_request.nrec_local=ntr;
    exact_objective_request.nrec_global=ntr_glob;
    exact_objective_request.hin=1;
    exact_objective_request.dtinv_help=DTINV_help;
    exact_objective_request.request_send=req_send;
    exact_objective_request.request_receive=req_rec;
    exact_status=visco_sh_exact_objective_shots(&exact_objective_request,
            &exact_objective_result,exact_only_values);
    exact_sh_require_collective_success(exact_status,
            "Exact SH objective only: objective evaluation failed.");
    /* as the FWI, which stops on a non-finite objective */
    for(exact_k=1;exact_k<=exact_only_shots;exact_k++){
        if(!isfinite(exact_only_values[exact_k-1])) break;
    }
    if(exact_k>exact_only_shots && !isfinite(exact_objective_result.objective)) exact_k=0;
    snprintf(exact_only_message,sizeof(exact_only_message),
             "Exact SH objective only: the objective of stage %d is not finite (first at shot %d; 0 = only the sum). "
             "Check the observed data and the model.",nstage,exact_k);
    exact_sh_require_collective_success(exact_k<=exact_only_shots,exact_only_message);
    exact_sh_require_collective_success(
            MYID==0 ? exact_sh_write_objective(exact_only_values,exact_only_shots,
                    exact_objective_result.objective,nstage) : 0,
            "Exact SH objective only: the output file <MISFIT_LOG_FILE>.objective cannot be written.");
    exact_sh_require_collective_success(
            visco_sh_exact_windows_report(nstage,0,exact_objective_result.objective),
            "Exact SH windows: the reports cannot be written.");
    if(MYID==0){
        printf("Exact SH objective only: stage %d shots %d objective %.17g\n",nstage,
               exact_only_shots,exact_objective_result.objective);
    }
    free(exact_only_values);
    continue;   /* next stage */
}
if(exact_stage_states!=NULL)   /* NULL for OPT_BOUNDS 0 and for a negative ITERMAX */
    exact_stage_states[nstage-1]=VISCO_PSV_EXACT_STAGE_MAX_ITERATIONS;
/* --------------------------------------
 * Begin of Full Waveform iteration loop
 * -------------------------------------- */
while(iter<=ITERMAX){

      /* Apply random objective waveform inversion */
      if(ROWI){
      
         /* fetch random number on MYID==0 */
         if(MYID==0){
      
            /* initialize random number generator */
      	    srand((unsigned)time(NULL));
      
      	    /* generate random number between 1 and 100 */
            ra = rand();
      	    ra1 = (ra % 100) + 1;
            
         }
      
         /* broadcast random number over all MPI processes */	       
         MPI_Barrier(MPI_COMM_WORLD);
         MPI_Bcast(&ra1,1,MPI_INT,0,MPI_COMM_WORLD);
      
         if(ra1<=50){LNORM=8;}
	 if(ra1>50){LNORM=2;}
      
         if(MYID==0){
            printf("ra1 = %d \t LNORM = %d \n", ra1, LNORM);      
         }
      
      }
        
      MPI_Barrier(MPI_COMM_WORLD);

if (MYID==0)
   {
   fprintf(FP,"\n\n\n ------------------------------------------------------------------\n");
   fprintf(FP,"\n\n\n                   TDFWI ITERATION %d \t of %d \n",iter,ITERMAX);
   fprintf(FP,"\n\n\n ------------------------------------------------------------------\n");
   }

if(OPT_STEP_SCALING!=0){
    /* SH-OPT-SCALE-01: class k is active from iteration INV_k_ITER on. */
    exact_w_primary=(iter>=INV_VS_ITER) ? OPT_WEIGHT_PRIMARY : 0.0f;
    exact_w_rho=(iter>=INV_RHO_ITER) ? OPT_WEIGHT_RHO : 0.0f;
    exact_w_q=(iter>=INV_QS_ITER) ? OPT_WEIGHT_Q : 0.0f;
    exact_sh_require_collective_success(
            exact_w_primary==0.0f && exact_w_rho==0.0f && exact_w_q==0.0f,
            "Exact viscoelastic SH FWI: no parameter class is active in this iteration (OPT_WEIGHT_* and INV_*_ITER).");
}

/* Rebuild solver-ready Base material from authoritative physical Q. */
exact_status=visco_sh_exact_prepare_visco_material(&exact_material_request);
exact_sh_require_collective_success(exact_status,
        "Exact SH Base material preparation failed.");

if(iter_true==1){

    for (i=1;i<=NX;i=i+IDX){ 
	for (j=1;j<=NY;j=j+IDY){
	
	if(INVMAT1==1){
	
	  fwiSH.Vs0[j][i] = matSH.pu[j][i];
	  fwiSH.Rho0[j][i] = matSH.prho[j][i];
	  fwiSH.Taus0[j][i] = matSH.ptaus[j][i];

        }
	  
                 
		 
	if(INVMAT1==2){
        
	  fwiSH.Vs0[j][i] = sqrt(matSH.pu[j][i]*matSH.prho[j][i]);
	  fwiSH.Rho0[j][i] = matSH.prho[j][i];
	  fwiSH.Taus0[j][i] = matSH.ptaus[j][i];
	
	}
	 
	if(INVMAT1==3){
        
	  fwiSH.Vs0[j][i] = matSH.pu[j][i];
	  fwiSH.Rho0[j][i] = matSH.prho[j][i];
	  fwiSH.Taus0[j][i] = matSH.ptaus[j][i];
	
	}  
	
    }
    }

/* ---------------------------------------------- */
/* calculate minimum and maximum model parameters */
/* ---------------------------------------------- */

	Vs_max = 0.0;
	rho_max = 0.0;
	taus_max = 0.0;
	
	Vs_min = 1e10;
	rho_min = 1e10;
	taus_min = 1e10; 
	
	Vs_avg = 0.0;
	rho_avg = 0.0; 
	 
        for (i=1;i<=NX;i=i+IDX){
           for (j=1;j<=NY;j=j+IDY){
	  
		 /* calculate maximum Vs */
		 if(matSH.pu[j][i] > Vs_max){
		     Vs_max = matSH.pu[j][i];
		 }
		 
		 /* calculate minimum Vs */
		 if(matSH.pu[j][i] < Vs_min){
		     Vs_min = matSH.pu[j][i];
		 }
		 
		 /* calculate average vs value */
		 Vs_avg += matSH.pu[j][i];		 
		 
		 /* calculate maximum rho */
		 if(matSH.prho[j][i] > rho_max){
		     rho_max = matSH.prho[j][i];
		 }

		 /* calculate minimum rho */
		 if(matSH.prho[j][i] < rho_min){
		     rho_min = matSH.prho[j][i];
		 }
		 
		 /* calculate average rho value */
		 rho_avg += matSH.prho[j][i];

		 /* calculate maximum taus */
		 if(matSH.ptaus[j][i] > taus_max){
		     taus_max = matSH.ptaus[j][i];
		 }

		 /* calculate minimum taus */
		 if(matSH.ptaus[j][i] < taus_min){
		     taus_min = matSH.ptaus[j][i];
		 }

	
           }
        }

	/* calculate minimum Vs, rho and taus of all CPUs*/
	
	Vs_sum = 0.0;
        MPI_Allreduce(&Vs_min,&Vs_sum,1,MPI_FLOAT,MPI_MAX,denise_sh_group_comm());
        C_vs_min=Vs_sum;
	
	rho_sum = 0.0;
        MPI_Allreduce(&rho_min,&rho_sum,1,MPI_FLOAT,MPI_MAX,denise_sh_group_comm());
        C_rho_min=rho_sum;

	taus_sum = 0.0;
        MPI_Allreduce(&taus_min,&taus_sum,1,MPI_FLOAT,MPI_MAX,denise_sh_group_comm());
        C_taus_min=taus_sum;
		
	/*if(MYID==0){
           printf("Vs_min = %e \t rho_min = %e \t taus_min = %e \n ",C_vs_min, C_rho_min, C_taus_min);	
	}*/
		
        /* calculate maximum Vs, rho and taus of all CPUs*/
	
	Vs_sum = 0.0;
        MPI_Allreduce(&Vs_max,&Vs_sum,1,MPI_FLOAT,MPI_MAX,denise_sh_group_comm());
        Vs_max=Vs_sum;
	
	rho_sum = 0.0;
        MPI_Allreduce(&rho_max,&rho_sum,1,MPI_FLOAT,MPI_MAX,denise_sh_group_comm());
        rho_max=rho_sum;

	taus_sum = 0.0;
        MPI_Allreduce(&taus_max,&taus_sum,1,MPI_FLOAT,MPI_MAX,denise_sh_group_comm());
        taus_max=taus_sum;
	
	/* calculate average Vs, rho and taus of all CPUs*/
	
	Vs_sum = 0.0;
        MPI_Allreduce(&Vs_avg,&Vs_sum,1,MPI_FLOAT,MPI_SUM,denise_sh_group_comm());
        Vs_avg=Vs_sum / (NXG*NYG);
	
	rho_sum = 0.0;
        MPI_Allreduce(&rho_avg,&rho_sum,1,MPI_FLOAT,MPI_SUM,denise_sh_group_comm());
        rho_avg=rho_sum / (NXG*NYG);

		
	/*if(MYID==0){
           printf("Vs_max = %e \t rho_max = %e \t taus_max = %e \n ",Vs_max, rho_max, taus_max);	
	}*/
	
	if(MYID==0){
           printf("Vs_avg = %e \t rho_max = %e \n ",Vs_avg, rho_avg);	
	}
	
	/* scaling factor for gradients normalized relative to mininum and maximum values*/
	/*C_vs = Vs_max - C_vs_min;
	C_rho = rho_max - C_rho_min;
	C_taus = taus_max - C_taus_min;*/
	
	/* scaling factor for gradients normalized relative to maximum values*/
	/*C_vs = Vs_max;
	C_rho = rho_max;
	C_taus = taus_max;*/
	
	/* scaling factor for gradients normalized relative to average values*/
	C_vs = Vs_avg;
	C_rho = rho_avg;
	
	C_vs_min = 0.0;
	C_rho_min = 0.0;
	C_taus_min = 0.0;

	/* scaling factor for gradients not normalized */
	/*C_vs = 1.0;
	C_rho = 1.0;
	C_taus = 1.0;
	
	C_vs_min = 0.0;
	C_rho_min = 0.0;
	C_taus_min = 0.0;*/
			       	
}

/* Open Log File for L2 norm */
if(MYID==0){
  if(iter_true==1){
    FPL2=fopen(MISFIT_LOG_FILE,"w");
  }

  if(iter_true>1){
    FPL2=fopen(MISFIT_LOG_FILE,"a");
  }
}

/* ---------------------------------------------------------------------------------------------------- */
/* --------- Calculate gradient and objective function using the adjoint state method ----------------- */
/* ---------------------------------------------------------------------------------------------------- */

memset(&exact_objective_request,0,sizeof(exact_objective_request));
exact_objective_request.agc=agc;
exact_objective_request.wave=&waveSH;
exact_objective_request.pml=&waveSH_PML;
exact_objective_request.material=&matSH;
exact_objective_request.fwi=&fwiSH;
exact_objective_request.mpi=&mpiPSV;
exact_objective_request.seismogram=&seisSH;
exact_objective_request.legacy_fwi_seismogram=&seisSHfwi;
exact_objective_request.acquisition=&acq;
exact_objective_request.hc=hc;
exact_objective_request.iter=iter;
exact_objective_request.nsrc=nsrc;
exact_objective_request.ns=ns;
exact_objective_request.nrec_local=ntr;
exact_objective_request.nrec_global=ntr_glob;
exact_objective_request.hin=1;
exact_objective_request.dtinv_help=DTINV_help;
exact_objective_request.source_energy=NULL;
if(OPT_PRECOND!=0){
    /* SH-PRECOND-01: energy of the forward runs of this gradient only. */
    for(exact_j=1;exact_j<=NY;exact_j++){
        for(exact_i=1;exact_i<=NX;exact_i++){
            exact_energy[exact_j][exact_i]=0.0f;
        }
    }
    exact_objective_request.source_energy=exact_energy;
}
exact_objective_request.receiver_energy=NULL;
exact_objective_request.request_send=req_send;
exact_objective_request.request_receive=req_rec;
exact_objective_request.grad_primary=exact_grad_primary;
exact_objective_request.grad_rho=exact_grad_rho;
exact_objective_request.grad_q=exact_grad_q;

exact_status=visco_sh_exact_objective_gradient(
        &exact_objective_request,&exact_objective_result);
exact_sh_require_collective_success(exact_status,
        "Exact SH objective-gradient evaluation failed.");
if(visco_sh_exact_stf_active()){
    /* SH-S3: signals of this gradient evaluation, before the stage filter. */
    exact_sh_require_collective_success(
            visco_sh_exact_stf_write(INV_MODELFILE,nstage,iter),
            "Exact SH STF output failed.");
}
exact_sh_require_collective_success(
        visco_sh_exact_windows_report(nstage,iter,exact_objective_result.objective),
        "Exact SH windows: the reports cannot be written.");
L2sum=exact_objective_result.objective;
seisSHfwi.L2=L2sum;

L2t[1]=L2sum;
L2t[4]=L2sum;

memset(&exact_optimizer_boundary,0,sizeof(exact_optimizer_boundary));
exact_optimizer_boundary.nx=NX;
exact_optimizer_boundary.ny=NY;
exact_optimizer_boundary.grad_raw_primary=exact_grad_primary;
exact_optimizer_boundary.grad_raw_rho=exact_grad_rho;
exact_optimizer_boundary.grad_raw_q=exact_grad_q;
exact_optimizer_boundary.optimizer_step_primary=exact_step_primary;
exact_optimizer_boundary.optimizer_step_rho=exact_step_rho;
exact_optimizer_boundary.optimizer_step_q=exact_step_q;
if(OPT_BOUNDS==1){
    /* SH-SCHRANKEN-01: cells at a bound that want to leave are taken out of
       this direction; the raw gradient itself stays complete. */
    exact_sh_require_collective_success(
            visco_sh_exact_bounds_block(&exact_bounds,exact_base_primary,
                    exact_grad_primary,&exact_bounds_counts),
            "Exact SH bounds: blocked cells failed.");
    if(exact_bounds_counts.movable==0){
        exact_stage_states[nstage-1]=VISCO_PSV_EXACT_STAGE_STATIONARY;
        exact_stage_subcases[nstage-1]=VISCO_PSV_EXACT_STOP_ALL_BLOCKED;
        if(MYID==0) fclose(FPL2);
        exact_sh_bounds_stage_end(nstage,iter,exact_stage_states[nstage-1],
                exact_stage_subcases[nstage-1],0,0);
        model_freq_out_SH_visc(exact_base_rho,exact_base_primary,exact_base_q,nstage,FC);
        break;
    }
    if(exact_bounds_counts.blocked>0)
        exact_optimizer_boundary.grad_raw_primary=exact_bounds.grad_masked;
}
if(OPT_STEP_SCALING==0){
exact_status=visco_sh_exact_build_steepest_subtractive_step(
        &exact_optimizer_boundary);
} else {
    memset(&exact_step_scaling,0,sizeof(exact_step_scaling));
    exact_step_scaling.scaling_mode=OPT_STEP_SCALING;
    exact_step_scaling.base_primary=exact_base_primary;
    exact_step_scaling.base_rho=exact_base_rho;
    exact_step_scaling.base_q=exact_base_q;
    exact_step_scaling.update_mask=exact_update_mask;
    exact_step_scaling.weight_primary=exact_w_primary;
    exact_step_scaling.weight_rho=exact_w_rho;
    exact_step_scaling.weight_q=exact_w_q;
    if(OPT_PRECOND==0 && SPATFILTER!=0){
        /* SH-SPATFILTER-01: q = T^(1/2) S T^(1/2) g (T = 1 without tapers). */
        exact_status=visco_sh_exact_spatfilter_build_step(&exact_spatfilter,
                &exact_optimizer_boundary,&exact_step_scaling,exact_taper,
                exact_work_primary,exact_work_rho,exact_work_q);
    } else if(OPT_PRECOND==0 && exact_taper==NULL){
    exact_status=visco_sh_exact_build_scaled_steepest_step(
            &exact_optimizer_boundary,&exact_step_scaling);
    } else if(OPT_PRECOND==0){
        /* SH-MASK: source taper as the metric factor, q = T * g. */
        exact_status=visco_sh_exact_build_preconditioned_step(
                &exact_optimizer_boundary,&exact_step_scaling,exact_taper,
                exact_work_primary,exact_work_rho,exact_work_q);
    } else {
        memset(&exact_precond_request,0,sizeof(exact_precond_request));
        exact_precond_request.precond_mode=OPT_PRECOND;
        exact_precond_request.nx=NX;
        exact_precond_request.ny=NY;
        exact_precond_request.epsilon=OPT_PRECOND_EPS;
        exact_precond_request.source_energy=exact_energy;
        exact_precond_request.receiver_term=exact_receiver_term;
        exact_precond_request.update_mask=exact_update_mask;
        exact_precond_request.precond=exact_precond;
        exact_sh_require_collective_success(
                visco_sh_exact_build_illumination_precond(&exact_precond_request),
                "Exact SH illumination preconditioner construction failed.");
        if(exact_taper!=NULL){
            /* SH-MASK: metric D = T * P (also the L-BFGS initial metric). */
            exact_sh_require_collective_success(
                    visco_sh_exact_apply_taper_metric(exact_precond,exact_taper,NX,NY),
                    "Exact SH source-taper metric failed.");
        }
        if(SPATFILTER!=0){
            /* SH-SPATFILTER-01: q = P^(1/2) S P^(1/2) g with P the metric above. */
            exact_status=visco_sh_exact_spatfilter_build_step(&exact_spatfilter,
                    &exact_optimizer_boundary,&exact_step_scaling,exact_precond,
                    exact_work_primary,exact_work_rho,exact_work_q);
        } else {
        exact_status=visco_sh_exact_build_preconditioned_step(
                &exact_optimizer_boundary,&exact_step_scaling,exact_precond,
                exact_work_primary,exact_work_rho,exact_work_q);
        }
    }
}
exact_sh_require_collective_success(exact_status,
        "Exact SH optimizer-boundary construction failed.");
if(OPT_BOUNDS==1 && exact_bounds_counts.blocked>0){
    /* SH-SCHRANKEN-01: again after preconditioner and smoothing, then the
       norm over the cells that are not blocked. */
    exact_sh_require_collective_success(
            visco_sh_exact_bounds_finish_step(&exact_bounds,exact_step_primary,
                    exact_update_mask,OPT_STEP_SCALING),
            "Exact SH bounds: direction without blocked cells failed.");
}
if(OPT_LBFGS==1){
    /* SH-LBFGS-01: replace the fallback direction in exact_step_* when the
       memory holds usable pairs (contract section 3.3). */
    memset(&exact_lbfgs_request,0,sizeof(exact_lbfgs_request));
    exact_lbfgs_request.nx=NX;
    exact_lbfgs_request.ny=NY;
    exact_lbfgs_request.base_primary=exact_base_primary;
    exact_lbfgs_request.base_rho=exact_base_rho;
    exact_lbfgs_request.base_q=exact_base_q;
    exact_lbfgs_request.grad_primary=exact_grad_primary;
    exact_lbfgs_request.grad_rho=exact_grad_rho;
    exact_lbfgs_request.grad_q=exact_grad_q;
    exact_lbfgs_request.update_mask=exact_update_mask;
    exact_lbfgs_request.precond=(OPT_PRECOND>0) ? exact_precond : exact_taper;
    exact_lbfgs_request.weight_primary=exact_w_primary;
    exact_lbfgs_request.weight_rho=exact_w_rho;
    exact_lbfgs_request.weight_q=exact_w_q;
    exact_lbfgs_request.step_primary=exact_step_primary;
    exact_lbfgs_request.step_rho=exact_step_rho;
    exact_lbfgs_request.step_q=exact_step_q;
    if(SPATFILTER!=0){
        /* SH-SPATFILTER-01: H0 = D^(1/2) S D^(1/2), Euclidean descent test. */
        exact_lbfgs_request.metric_apply=visco_sh_exact_spatfilter_apply;
        exact_lbfgs_request.metric_context=&exact_spatfilter;
    }
    if(OPT_BOUNDS==1) exact_lbfgs_request.blocked=exact_bounds.blocked;
    exact_sh_require_collective_success(
            visco_sh_exact_lbfgs_step(&exact_lbfgs,&exact_lbfgs_request,
                    &exact_lbfgs_report),
            "Exact SH L-BFGS direction failed.");
    if(MYID==0){
        printf("Exact SH L-BFGS: stage %d iteration %d action %s pair %s pairs %d curvature %e gamma %e descent %e kappa %e\n",
               nstage,iter,exact_lbfgs_action_names[exact_lbfgs_report.action],
               exact_lbfgs_pair_names[exact_lbfgs_report.pair],
               exact_lbfgs_report.pairs_used,exact_lbfgs_report.curvature,
               exact_lbfgs_report.gamma,exact_lbfgs_report.descent,
               exact_lbfgs_report.kappa);
    }
}
if(OPT_DIAG_OUT==1){
    exact_sh_write_diag_field(exact_grad_primary,INVMAT1==1 ? "grad_vs" : "grad_mu",nstage,iter);
    exact_sh_write_diag_field(exact_grad_rho,"grad_rho",nstage,iter);
    exact_sh_write_diag_field(exact_grad_q,"grad_qs",nstage,iter);
    exact_sh_write_diag_field(exact_step_primary,INVMAT1==1 ? "step_vs" : "step_mu",nstage,iter);
    exact_sh_write_diag_field(exact_step_rho,"step_rho",nstage,iter);
    exact_sh_write_diag_field(exact_step_q,"step_qs",nstage,iter);
    if(OPT_PRECOND!=0){
        exact_sh_write_diag_field(exact_energy,"energy",nstage,iter);
        exact_sh_write_diag_field(exact_precond,"precond",nstage,iter);
    }
    if(exact_mask_active){
        /* SH-MASK: effective mask (CPML, file, T = 0) and source taper. */
        exact_sh_write_diag_field(exact_update_mask,"update_mask",nstage,iter);
        if(exact_taper!=NULL)
            exact_sh_write_diag_field(exact_taper,"taper",nstage,iter);
    }
    if(OPT_BOUNDS==1)
        exact_sh_write_diag_field(exact_bounds.blocked,"blocked",nstage,iter);
    if(OPT_PRECOND_REC_TERM==1 && !exact_rterm_written){
        /* SH-PRECOND-TOPO-01 A: the receiver-sum term, once. */
        exact_sh_write_diag_field(exact_receiver_term,"rterm",nstage,iter);
        exact_rterm_written=1;
    }
}

opteps_vs=0.0;
opteps_rho=0.0;

/* ============================================================================================================================*/
/* =============================================== test loop L2 ===============================================================*/
/* ============================================================================================================================*/

/* set min_iter_help to initial global value of MIN_ITER */
if(iter==1){min_iter_help=MIN_ITER;}

memset(&exact_trial_state,0,sizeof(exact_trial_state));
exact_trial_state.nx=NX;
exact_trial_state.ny=NY;
exact_trial_state.primary_bounds_enabled=(INVMAT1==1);
exact_trial_state.primary_lower=VSLOWERLIM;
exact_trial_state.primary_upper=VSUPPERLIM;
exact_trial_state.rho_lower=RHOLOWERLIM;
exact_trial_state.rho_upper=RHOUPPERLIM;
exact_trial_state.q_lower=QSLOWERLIM;
exact_trial_state.q_upper=QSUPPERLIM;
exact_trial_state.q_mapping=&exact_q_mapping;
exact_trial_state.base_primary=exact_base_primary;
exact_trial_state.base_rho=exact_base_rho;
exact_trial_state.base_q=exact_base_q;
exact_trial_state.optimizer_step_primary=exact_step_primary;
exact_trial_state.optimizer_step_rho=exact_step_rho;
exact_trial_state.optimizer_step_q=exact_step_q;
exact_trial_state.trial_primary=exact_trial_primary;
exact_trial_state.trial_rho=exact_trial_rho;
exact_trial_state.trial_q=exact_trial_q;
exact_trial_state.trial_tau=exact_trial_tau;

memset(&exact_trial_objective,0,sizeof(exact_trial_objective));
exact_trial_objective.trial_state=exact_trial_state;
exact_trial_objective.trial_material=&exact_trial_material;
exact_trial_objective.mechanisms=L;
exact_trial_objective.dt=DT;
exact_trial_objective.frequencies_hz=FL;
exact_trial_objective.peta=exact_peta;
exact_trial_objective.objective=exact_objective_request;
exact_trial_objective.objective.source_energy=NULL;
exact_trial_objective.objective.material=&exact_trial_material;
exact_trial_objective.objective.grad_primary=NULL;
exact_trial_objective.objective.grad_rho=NULL;
exact_trial_objective.objective.grad_q=NULL;
if(OPT_BOUNDS==1){
    exact_trial_objective.project_trial=visco_sh_exact_bounds_project_trial;
    exact_trial_objective.project_context=&exact_bounds;
}

memset(&exact_line_search,0,sizeof(exact_line_search));
exact_line_search.trial_objective=exact_trial_objective;
exact_line_search.base_objective=L2sum;
exact_initial_alpha=visco_sh_exact_initial_alpha(EPS_SCALE,OPT_ALPHA_ADAPT,
        OPT_ALPHA_ADAPT_FACTOR,iter,exact_previous_alpha);
if((OPT_ALPHA_ADAPT==1)&&(MYID==0)){
    printf("Exact SH initial alpha: iteration %d alpha_start %e\n",iter,exact_initial_alpha);
}
exact_line_search.initial_alpha=exact_initial_alpha;
exact_line_search.scale_factor=SCALEFAC;
exact_line_search.max_retries=STEPMAX;
if(OPT_BOUNDS==1){
    /* SH-SCHRANKEN-01: projected line search. */
    memset(&exact_bounds_search,0,sizeof(exact_bounds_search));
    exact_bounds_search.line_search=exact_line_search;
    exact_bounds_search.bounds=&exact_bounds;
    exact_bounds_search.gradient=exact_grad_primary;
    exact_status=step_length_est_sh_visc_exact_bounds(
            &exact_bounds_search,&exact_bounds_result);
    exact_sh_require_collective_success(exact_status,
            "Exact SH projected line search failed.");
    if(exact_bounds_result.state!=VISCO_PSV_EXACT_STAGE_RUNNING){
        exact_stage_states[nstage-1]=exact_bounds_result.state;
        exact_stage_subcases[nstage-1]=exact_bounds_result.subcase;
        if(MYID==0) fclose(FPL2);
        exact_sh_bounds_stage_end(nstage,iter,exact_bounds_result.state,
                exact_bounds_result.subcase,exact_bounds_result.trials,
                exact_bounds_result.forwards);
        model_freq_out_SH_visc(exact_base_rho,exact_base_primary,exact_base_q,nstage,FC);
        break;
    }
    exact_line_search_result.selected_alpha=exact_bounds_result.alpha;
    exact_line_search_result.selected_objective=exact_bounds_result.objective;
    exact_line_search_result.candidate_count=exact_bounds_result.forwards;
    exact_line_search_result.bracketed=exact_bounds_result.bracketed;
} else {
exact_status=step_length_est_sh_visc_exact(
        &exact_line_search,&exact_line_search_result);
exact_sh_require_collective_success(exact_status,
        "Exact physical-Q SH line search failed.");
}

/* Rebuild the selected accepted state through B2, then reconcile all ranks
   before committing any authoritative Base cell. */
exact_trial_state.alpha=exact_line_search_result.selected_alpha;
exact_status=visco_sh_exact_build_trial_parameter_state(&exact_trial_state);
exact_sh_require_collective_success(exact_status,
        "Exact SH accepted Trial construction failed.");
if(OPT_BOUNDS==1){
    /* SH-SCHRANKEN-01: the same projection gives exactly the tested model. */
    exact_sh_require_collective_success(
            visco_sh_exact_bounds_project_trial(&exact_bounds,&exact_trial_state),
            "Exact SH bounds: projection of the accepted Trial failed.");
    exact_sh_require_collective_success(
            visco_sh_exact_bounds_count_at(&exact_bounds,exact_trial_primary,exact_bounds_at),
            "Exact SH bounds: cell count failed.");
    if(MYID==0){
        printf("Exact SH bounds: stage %d iteration %d alpha %.9e clamped %ld blocked %ld "
               "at_lower %ld at_upper %ld free %ld changed %ld trials %d forwards %d parabola %d "
               "g.s %.12e J0 %.12e J %.12e state %s\n",nstage,iter,exact_bounds_result.alpha,
               exact_bounds_result.step.clamped,exact_bounds_counts.blocked,
               exact_bounds_at[0],exact_bounds_at[1],exact_bounds_counts.free_cells,
               exact_bounds_result.step.changed,exact_bounds_result.trials,
               exact_bounds_result.forwards,exact_bounds_result.parabola_selected,
               exact_bounds_result.step.gts,L2sum,exact_bounds_result.objective,
               visco_psv_exact_stage_state_name(exact_bounds_result.state));
    }
} else if(OPT_DIAG_OUT==1 && INVMAT1==1){
    /* SH-SCHRANKEN-01: cells the old rule put back to their old value. */
    exact_sh_require_collective_success(
            visco_sh_exact_bounds_count_resets(&exact_trial_state,exact_bounds_at),
            "Exact SH bounds: cell count failed.");
    if(MYID==0){
        printf("Exact SH bounds: stage %d iteration %d OPT_BOUNDS 0 reset_lower %ld reset_upper %ld\n",
               nstage,iter,exact_bounds_at[0],exact_bounds_at[1]);
    }
}
if(exact_mask_active){
    /* SH-MASK diagnostics of the accepted update (fixed cells must be 0). */
    exact_mask_base[0]=exact_base_primary;
    exact_mask_base[1]=exact_base_rho;
    exact_mask_base[2]=exact_base_q;
    exact_mask_trial[0]=exact_trial_primary;
    exact_mask_trial[1]=exact_trial_rho;
    exact_mask_trial[2]=exact_trial_q;
    exact_sh_require_collective_success(
            visco_sh_exact_mask_change_report(exact_mask_base,exact_mask_trial,
                    exact_update_mask,exact_taper,NX,NY,POS[1],POS[2],NYG,
                    &exact_mask_report),
            "Exact SH update-mask report failed.");
    if(MYID==0){
        printf("Exact SH update mask: stage %d iteration %d fixed_change_max %e "
               "taper_share %e max_change %e at x %e y %e\n",nstage,iter,
               exact_mask_report.fixed_change_max,exact_mask_report.taper_share,
               exact_mask_report.max_change,(double)exact_mask_report.max_i*DH,
               (double)exact_mask_report.max_j*DH);
    }
    if(exact_rec_taper!=NULL || exact_topo_taper!=NULL){
        /* SH-PRECOND-TOPO-01: change share on cells with T_rec < 1 and with
           T_topo < 1 (-1 for a switch that is off). */
        exact_rec_taper_share=-1.0;
        exact_topo_taper_share=-1.0;
        if(exact_rec_taper!=NULL){
            exact_sh_require_collective_success(
                    visco_sh_exact_mask_change_report(exact_mask_base,exact_mask_trial,
                            exact_update_mask,exact_rec_taper,NX,NY,POS[1],POS[2],NYG,
                            &exact_topo_report),
                    "Exact SH receiver-taper report failed.");
            exact_rec_taper_share=exact_topo_report.taper_share;
        }
        if(exact_topo_taper!=NULL){
            exact_sh_require_collective_success(
                    visco_sh_exact_mask_change_report(exact_mask_base,exact_mask_trial,
                            exact_update_mask,exact_topo_taper,NX,NY,POS[1],POS[2],NYG,
                            &exact_topo_report),
                    "Exact SH topography-taper report failed.");
            exact_topo_taper_share=exact_topo_report.taper_share;
        }
        if(MYID==0){
            printf("Exact SH receiver/topography taper: stage %d iteration %d "
                   "rec_taper_share %e topo_taper_share %e\n",nstage,iter,
                   exact_rec_taper_share,exact_topo_taper_share);
        }
    }
}

for(exact_j=1;exact_j<=NY;exact_j++){
    for(exact_i=1;exact_i<=NX;exact_i++){
        exact_base_primary[exact_j][exact_i]=exact_trial_primary[exact_j][exact_i];
        exact_base_rho[exact_j][exact_i]=exact_trial_rho[exact_j][exact_i];
        exact_base_q[exact_j][exact_i]=exact_trial_q[exact_j][exact_i];
    }
}

/* Regenerate accepted Tau, halos, and material caches solely from Base Q. */
exact_status=visco_sh_exact_prepare_visco_material(&exact_material_request);
exact_sh_require_collective_success(exact_status,
        "Exact SH accepted Base material rebuild failed.");

eps_scale=exact_line_search_result.selected_alpha;
exact_previous_alpha=exact_line_search_result.selected_alpha;
opteps_vp=eps_scale;
step3=0;
epst1[1]=0.0f;
epst1[2]=eps_scale;
epst1[3]=eps_scale;
L2t[2]=exact_line_search_result.selected_objective;
L2t[3]=exact_line_search_result.selected_objective;

/* write log-parameter files */
if(MYID==0){
printf("MYID = %d \t opteps_vp = %e \t opteps_vs = %e \t opteps_rho = %e \n",MYID,opteps_vp,opteps_vs,opteps_rho);
printf("MYID = %d \t L2t[1] = %e \t L2t[2] = %e \t L2t[3] = %e \t L2t[4] = %e \n",MYID,L2t[1],L2t[2],L2t[3],L2t[4]);
printf("MYID = %d \t epst1[1] = %e \t epst1[2] = %e \t epst1[3] = %e \n",MYID,epst1[1],epst1[2],epst1[3]);

/*output of log file for combined inversion*/
if(iter_true==1 && GRAVITY){
    LAMBDA = fopen("gravity/lambda.dat","w");
}
if(iter_true>1 && GRAVITY){
    LAMBDA = fopen("gravity/lambda.dat","a");
}

if(GRAVITY){
    fprintf(LAMBDA,"%d \t %d \t %e \t %e \t %e \t %e \t %e \t %e \t %e \n",nstage,iter,LAM_GRAV,L2sum,L2_grav,L2t[4],LAM_GRAV_GRAD,FWImax_all,GRAVmax_all);
    fclose(LAMBDA);
}

}

if(MYID==0){
if (TIME_FILT==0){
	fprintf(FPL2,"%e \t %e \t %e \t %e \t %e \t %e \t %e \t %e \t %d \n",opteps_vp,epst1[1],epst1[2],epst1[3],L2t[1],L2t[2],L2t[3],L2t[4],nstage);}
else{
	fprintf(FPL2,"%e \t %e \t %e \t %e \t %e \t %e \t %e \t %e \t %f \t %f \t %d \n",opteps_vp,epst1[1],epst1[2],epst1[3],L2t[1],L2t[2],L2t[3],L2t[4],FC_START,FC,nstage);}}


/* saving history of final L2*/
fwi_misfit_record(&misfit_history, iter, L2t[4]);

if(MYID==0){	
/*	fprintf(FPL2,"=============================================================\n");
	fprintf(FPL2,"=============================================================\n");
	fprintf(FPL2,"STATISTICS FOR ITERATION STEP %d \n",iter);
	fprintf(FPL2,"=============================================================\n");
	fprintf(FPL2,"=============================================================\n");*/
/*	fprintf(FPL2,"Low-pass filter at %e Hz\n",freq);
	fprintf(FPL2,"----------------------------------------------\n");
*/	/*fprintf(FPL2,"L2 at iteration step n = %e \n",L2);*/
/*        fprintf(FPL2,"%e \t %e \t %e \t %e \t %e \t %e \t %e \t %e \n",EPSILON,EPSILON_u,EPSILON_rho,L2t[4],betaVp,betaVs,betarho,sqrt(C_vp));*/

	/*fprintf(FPL2,"----------------------------------------------\n");*/
/*	fprintf(FPL2,"=============================================================\n");
	fprintf(FPL2,"=============================================================\n\n\n");*/
}

if(MYID==0){
  fclose(FPL2);
}

{

float diff=0.0, pro=PRO;

	if (fwi_misfit_should_stop(&misfit_history, iter, min_iter_help,
	                           step3 == 1, pro, &diff)) {

		/* output of the model at the end of given FWI stage */
		if(INV_MOD_OUT==0){
		    model_freq_out_SH_visc(exact_base_rho,exact_base_primary,exact_base_q,nstage,FC);
		}
		if(INV_MOD_OUT==1){
		    model_it_out_SH_visc(exact_base_rho,exact_base_primary,exact_base_q,nstage,iter,FC);
		}
		exact_sh_report_stage_model(nstage,iter);

        	if(MYID==0){
			if(step3==1){
			        printf("\n Steplength estimation failed step3=%d \n Changing to next FWI stage \n",step3);
			}
			else{
  				printf("\n Reached the abort criterion of pro=%e and diff=%e \n Changing to next FWI stage \n",pro,diff);
			}
	
		}
		if(OPT_BOUNDS==1) exact_stage_states[nstage-1]=VISCO_PSV_EXACT_STAGE_CONVERGED;
		break;
	}
}

/* output of the model after each FWI iteration */
if(INV_MOD_OUT==1){
    model_it_out_SH_visc(exact_base_rho,exact_base_primary,exact_base_q,nstage,iter,FC);
}

/* the stage ends with ITERMAX */
if(iter>=ITERMAX){
    if(INV_MOD_OUT==0){
        model_freq_out_SH_visc(exact_base_rho,exact_base_primary,exact_base_q,nstage,FC);
    }
    exact_sh_report_stage_model(nstage,iter);
}

iter++;
iter_true++;

/* ====================================== */
} /* end of fullwaveform iteration loop*/
/* ====================================== */

} /* End of FWI-workflow loop */

if(exact_stage_states!=NULL)
    exact_sh_bounds_stage_summary(exact_stage_states,exact_stage_subcases,stagemax);
free(exact_stage_states);
free(exact_stage_subcases);
visco_sh_exact_bounds_free(&exact_bounds);

/* deallocate memory for SH forward problem */
dealloc_SH(&waveSH,&waveSH_PML);

/* deallocation of memory */
free_matrix(exact_base_primary,1,NY,1,NX);
free_matrix(exact_base_rho,1,NY,1,NX);
free_matrix(exact_base_q,1,NY,1,NX);
free_matrix(exact_grad_primary,1,NY,1,NX);
free_matrix(exact_grad_rho,1,NY,1,NX);
free_matrix(exact_grad_q,1,NY,1,NX);
free_matrix(exact_step_primary,1,NY,1,NX);
free_matrix(exact_step_rho,1,NY,1,NX);
free_matrix(exact_step_q,1,NY,1,NX);
if(exact_update_mask!=NULL) free_matrix(exact_update_mask,1,NY,1,NX);
if(exact_taper!=NULL) free_matrix(exact_taper,1,NY,1,NX);
if(exact_rec_taper!=NULL) free_matrix(exact_rec_taper,1,NY,1,NX);
if(exact_topo_taper!=NULL) free_matrix(exact_topo_taper,1,NY,1,NX);
if(exact_topo_gain!=NULL) free_matrix(exact_topo_gain,1,NY,1,NX);
if(exact_energy!=NULL) free_matrix(exact_energy,1,NY,1,NX);
if(exact_precond!=NULL) free_matrix(exact_precond,1,NY,1,NX);
if(exact_receiver_term!=NULL) free_matrix(exact_receiver_term,1,NY,1,NX);
if(exact_work_primary!=NULL) free_matrix(exact_work_primary,1,NY,1,NX);
if(exact_work_rho!=NULL) free_matrix(exact_work_rho,1,NY,1,NX);
if(exact_work_q!=NULL) free_matrix(exact_work_q,1,NY,1,NX);
visco_sh_exact_lbfgs_free(&exact_lbfgs);
visco_sh_exact_spatfilter_free(&exact_spatfilter);
if(exact_spatfilter_mask!=NULL) free_matrix(exact_spatfilter_mask,1,NY,1,NX);
free_matrix(exact_trial_primary,1,NY,1,NX);
free_matrix(exact_trial_rho,1,NY,1,NX);
free_matrix(exact_trial_q,1,NY,1,NX);
free_matrix(exact_trial_tau,1,NY,1,NX);
free_vector(exact_peta,1,L);
exact_sh_free_material(&exact_trial_material,nd,NX,NY,L);

free_matrix(fwiSH.Vs0,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.Rho0,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.Taus0,-nd+1,NY+nd,-nd+1,NX+nd);

free_matrix(matSH.prho,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.prho_old,-nd+1,NY+nd,-nd+1,NX+nd);

free_matrix(matSH.pu,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.pu_old,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(matSH.puipjp,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(matSH.puip,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(matSH.pujp,-nd+1,NY+nd,-nd+1,NX+nd);

free_matrix(fwiSH.ptaus_old,-nd+1,NY+nd,-nd+1,NX+nd);

free_matrix(mpiPSV.bufferlef_to_rig,1,NY,1,fdo3);
free_matrix(mpiPSV.bufferrig_to_lef,1,NY,1,fdo3);
free_matrix(mpiPSV.buffertop_to_bot,1,NX,1,fdo3);
free_matrix(mpiPSV.bufferbot_to_top,1,NX,1,fdo3);

free_vector(hc,0,6);

free_matrix(fwiSH.gradg_rho,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.gradp_rho,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.waveconv_rho,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.waveconv_rho_s,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.waveconv_rho_shot,-nd+1,NY+nd,-nd+1,NX+nd);

free_matrix(fwiSH.gradg_u,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.gradp_u,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.waveconv_u,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.waveconv_mu,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.waveconv_u_shot,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.waveconv_u_x_shot,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.waveconv_u_y_shot,-nd+1,NY+nd,-nd+1,NX+nd);

free_matrix(fwiSH.gradg_ts,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.gradp_ts,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.waveconv_ts,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.waveconv_ts_s,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(fwiSH.waveconv_ts_shot,-nd+1,NY+nd,-nd+1,NX+nd);

free_vector(fwiSH.forward_prop_sxz,1,NY*NX*NT);
free_vector(fwiSH.forward_prop_syz,1,NY*NX*NT);
free_vector(fwiSH.forward_prop_rho_z,1,NY*NX*NT);

free_matrix(fwiSH.forward_prop_rxz,1,NY*NX*NT,1,L);
free_matrix(fwiSH.forward_prop_ryz,1,NY*NX*NT,1,L);

if(EPRECOND==4){
   free_matrix(fwiSH.hess_mu2,-nd+1,NY+nd,-nd+1,NX+nd);
   free_matrix(fwiSH.hess_rho2,-nd+1,NY+nd,-nd+1,NX+nd);
   free_matrix(fwiSH.hess_ts2,-nd+1,NY+nd,-nd+1,NX+nd);
   free_matrix(fwiSH.hess_vs2,-nd+1,NY+nd,-nd+1,NX+nd);
   free_matrix(fwiSH.hess_rho2p,-nd+1,NY+nd,-nd+1,NX+nd);
   
   free_matrix(fwiSH.hess_muts,-nd+1,NY+nd,-nd+1,NX+nd);
   free_matrix(fwiSH.hess_murho,-nd+1,NY+nd,-nd+1,NX+nd);
   free_matrix(fwiSH.hess_tsrho,-nd+1,NY+nd,-nd+1,NX+nd);   
}

 visco_sh_exact_windows_free();   /* SH-FENSTER-01 */

 /* free memory for global source positions */
 free_matrix(acq.srcpos,1,8,1,nsrc);

 /* free memory for source position definition */
 free_matrix(acq.srcpos1,1,8,1,1);
 
 /* free memory for abort criterion */
 		
 free_dvector(L2t,1,4);
 free_vector(epst1,1,3);

 if(READREC!=2){

    if (SEISMO) free_imatrix(acq.recpos,1,3,1,ntr_glob);

    if ((ntr>0) && (SEISMO)){

            free_imatrix(acq.recpos_loc,1,3,1,ntr);
            acq.recpos_loc = NULL;
 
            switch (SEISMO){
            case 1 : /* particle velocities only */
                    free_matrix(seisSH.sectionvz,1,ntr,1,ns);
                    seisSH.sectionvz=NULL;
                    break;

             }

    }

    free_matrix(seisSHfwi.sectionread,1,ntr_glob,1,ns);
    free_ivector(acq.recswitch,1,ntr_glob);
    
    if(QUELLTYPB){
       free_matrix(seisSHfwi.sectionvzdata,1,ntr,1,ns);
       free_matrix(seisSHfwi.sectionvzdiff,1,ntr,1,ns);
       free_matrix(seisSHfwi.sectionvzdiffold,1,ntr,1,ns);
    }

    if(SEISMO){
        free_matrix(seisSH.fulldata_vz,1,ntr_glob,1,NT); 
    }
 
 }

 free_ivector(DTINV_help,1,NT);
 
 /* free memory for viscoelastic modeling variables */ 
free_matrix(matSH.pqs,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(matSH.ptaus,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(matSH.ptausipjp,-nd+1,NY+nd,-nd+1,NX+nd);
free_vector(matSH.peta,1,L);
free_vector(matSH.etaip,1,L);
free_vector(matSH.etajm,1,L);
free_vector(matSH.bip,1,L);
free_vector(matSH.bjm,1,L);
free_vector(matSH.cip,1,L);
free_vector(matSH.cjm,1,L);
free_matrix(matSH.f,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(matSH.fipjp,-nd+1,NY+nd,-nd+1,NX+nd);
free_matrix(matSH.g,-nd+1,NY+nd,-nd+1,NX+nd);
free_f3tensor(matSH.dip,-nd+1,NY+nd,-nd+1,NX+nd,1,L);
free_f3tensor(matSH.d,-nd+1,NY+nd,-nd+1,NX+nd,1,L);
free_f3tensor(matSH.e,-nd+1,NY+nd,-nd+1,NX+nd,1,L);


if(GRAVITY){

  free_matrix(gravpos,1,2,1,ngrav);
  free_vector(gz_mod,1,ngrav);
  free_vector(gz_res,1,ngrav);

  if(GRAVITY==2){
    free_matrix(grad_grav,1,NY,1,NX);
  }

}
 
/* de-allocate buffer for messages */
MPI_Buffer_detach(buff_addr,&buffsize);

MPI_Barrier(MPI_COMM_WORLD);

if (MYID==0){
	fprintf(FP,"\n **Info from main (written by PE %d): \n",MYID);
	fprintf(FP," CPU time of program per PE: %li seconds.\n",clock()/CLOCKS_PER_SEC);
	time8=MPI_Wtime();
	fprintf(FP," Total real time of program: %4.2f seconds.\n",time8-time1);
	time_av_v_update=time_av_v_update/(double)NT;
	time_av_s_update=time_av_s_update/(double)NT;
	time_av_v_exchange=time_av_v_exchange/(double)NT;
	time_av_s_exchange=time_av_s_exchange/(double)NT;
	time_av_timestep=time_av_timestep/(double)NT;
	/* fprintf(FP," Average times for \n");
	fprintf(FP," velocity update:  \t %5.3f seconds  \n",time_av_v_update);
	fprintf(FP," stress update:  \t %5.3f seconds  \n",time_av_s_update);
	fprintf(FP," velocity exchange:  \t %5.3f seconds  \n",time_av_v_exchange);
	fprintf(FP," stress exchange:  \t %5.3f seconds  \n",time_av_s_exchange);
	fprintf(FP," timestep:  \t %5.3f seconds  \n",time_av_timestep);*/		
}

fclose(FP);


}



