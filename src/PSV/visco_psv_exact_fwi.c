/* Active five-parameter viscoelastic P/SV steepest-descent lifecycle. */
#include "fd.h"
#include "visco_psv_exact_bounds.h"
#include "visco_psv_exact_linesearch.h"
#include "visco_psv_exact_opt_tools.h"
#include <limits.h>

extern int NX, NY, MYID_SHOT, POS[3], STEPMAX, NPROCX, NPROCY;
extern int INV_VP_ITER, INV_VS_ITER, INV_RHO_ITER, INV_QS_ITER;
extern int Q_PARAMETERIZATION_MODE;
extern float EPS_SCALE, SCALEFAC;
extern float VPLOWERLIM, VPUPPERLIM, VSLOWERLIM, VSUPPERLIM;
extern float RHOLOWERLIM, RHOUPPERLIM, QSLOWERLIM, QSUPPERLIM;
extern float *FL, Q_APPROX_FMIN, Q_APPROX_FMAX, Q_APPROX_DF;
extern char INV_MODELFILE[STRING_SIZE], JACOBIAN[STRING_SIZE];
extern MPI_Comm SHOT_COMM;
extern int OPT_BOUNDS, OPT_DIAG_OUT;
extern int NXG;
extern float SRTRADIUS;
/* PSV-P-2c (docs/psv_p2c.md) */
extern int OPT_ALPHA_ADAPT, OPT_LS_FAIL_NEXT_STAGE, ITERMAX;
extern float OPT_ALPHA_ADAPT_FACTOR;
/* PSV-OPT-WERKZEUGE-01 W3 (record 199) */
extern int OPT_LS_PARABOLA, OPT_STEP_SCALING;
/* PSV-PRO-01 (docs/psv_p2c.md 3a): stage end by stagnation */
extern int MIN_ITER;
extern float PRO;


enum { EXACT_VP, EXACT_VS, EXACT_RHO, EXACT_QP, EXACT_QS, EXACT_FIELDS };
static const char *field_name[EXACT_FIELDS]={"vp","vs","rho","qp","qs"};

static void copy_field(float **from,float **to){
    int i,j;
    for(i=1;i<=NX;i++) for(j=1;j<=NY;j++) to[j][i]=from[j][i];
}

static double maximum_abs(float **field){
    int i,j;
    double result=0.0;
    for(i=1;i<=NX;i++) for(j=1;j<=NY;j++)
        if(fabs((double)field[j][i])>result) result=fabs((double)field[j][i]);
    return result;
}

static void global_maxima(float ***fields,double result[EXACT_FIELDS],
                          int owner[EXACT_FIELDS]){
    struct { double value; int rank; } local,global;
    double local_max[EXACT_FIELDS];
    int k;
    for(k=0;k<EXACT_FIELDS;k++) local_max[k]=maximum_abs(fields[k]);
    MPI_Allreduce(local_max,result,EXACT_FIELDS,MPI_DOUBLE,MPI_MAX,SHOT_COMM);
    for(k=0;k<EXACT_FIELDS;k++){
        local.value=local_max[k]; local.rank=MYID_SHOT;
        MPI_Allreduce(&local,&global,1,MPI_DOUBLE_INT,MPI_MAXLOC,SHOT_COMM);
        owner[k]=global.rank;
    }
}

/* Cells that keep their start value: PSV-P-5 the fluid rows above the
 * seafloor (record 184 = 1); P6-C1 the cells above the surface and in the
 * sponge (record 202 = 1). */
static int fixed_cell(int j,int i){
    return psv_fluid_contact_fluid_row(POS[2]*NY+j) || psv_topo_c1_fixed_cell(j,i);
}

/* PSV-P-5: global maxima of |field| over the cells that may change. */
static void solid_maxima(float ***fields,double result[EXACT_FIELDS]){
    double local_max[EXACT_FIELDS];
    int i,j,k;
    for(k=0;k<EXACT_FIELDS;k++){
        local_max[k]=0.0;
        for(j=1;j<=NY;j++) for(i=1;i<=NX;i++){
            double v=fabs((double)fields[k][j][i]);
            if(!fixed_cell(j,i) && v>local_max[k]) local_max[k]=v;
        }
    }
    MPI_Allreduce(local_max,result,EXACT_FIELDS,MPI_DOUBLE,MPI_MAX,SHOT_COMM);
}

static void rebuild_tau(struct matPSV *material,
                        const struct q_tau_mapping *mapping){
    int i,j;
    if(psv_topo_c1_fwi_active()) return;   /* P6-C1: elastic, no tau */
    for(i=1;i<=NX;i++) for(j=1;j<=NY;j++){
        /* PSV-P-5: fluid cells (record 184 = 1, rows above the seafloor)
         * are lossless. */
        if(psv_fluid_contact_fluid_row(POS[2]*NY+j)){
            material->ptaup[j][i]=0.0f;
            material->ptaus[j][i]=0.0f;
            continue;
        }
        material->ptaup[j][i]=q_to_tau(material->pqp[j][i],mapping);
        material->ptaus[j][i]=q_to_tau(material->pqs[j][i],mapping);
    }
}

static int trial_from_base(struct matPSV *material,float ***base,
                           float ***direction,double alpha){
    int i,j,k;
    double value[EXACT_FIELDS];
    for(i=1;i<=NX;i++) for(j=1;j<=NY;j++){
        /* fixed cells have a zero direction and are not checked */
        if(fixed_cell(j,i)) continue;
        for(k=0;k<EXACT_FIELDS;k++)
            value[k]=(double)base[k][j][i]-alpha*(double)direction[k][j][i];
        if(!isfinite(value[EXACT_VP]) || value[EXACT_VP]<VPLOWERLIM || value[EXACT_VP]>VPUPPERLIM ||
           !isfinite(value[EXACT_VS]) || value[EXACT_VS]<VSLOWERLIM || value[EXACT_VS]>VSUPPERLIM ||
           !isfinite(value[EXACT_RHO]) || value[EXACT_RHO]<RHOLOWERLIM || value[EXACT_RHO]>RHOUPPERLIM ||
           !isfinite(value[EXACT_QP]) || value[EXACT_QP]<=0.0 ||
           !isfinite(value[EXACT_QS]) || value[EXACT_QS]<=0.0 ||
           (QSLOWERLIM>0.0 && (value[EXACT_QP]<QSLOWERLIM || value[EXACT_QS]<QSLOWERLIM)) ||
           (QSUPPERLIM>0.0 && (value[EXACT_QP]>QSUPPERLIM || value[EXACT_QS]>QSUPPERLIM)))
            return 0;
    }
    for(i=1;i<=NX;i++) for(j=1;j<=NY;j++){
        material->ppi[j][i]=(float)(base[EXACT_VP][j][i]-alpha*direction[EXACT_VP][j][i]);
        material->pu[j][i]=(float)(base[EXACT_VS][j][i]-alpha*direction[EXACT_VS][j][i]);
        material->prho[j][i]=(float)(base[EXACT_RHO][j][i]-alpha*direction[EXACT_RHO][j][i]);
        material->pqp[j][i]=(float)(base[EXACT_QP][j][i]-alpha*direction[EXACT_QP][j][i]);
        material->pqs[j][i]=(float)(base[EXACT_QS][j][i]-alpha*direction[EXACT_QS][j][i]);
    }
    return 1;
}

/* P-2b.2 (OPT_BOUNDS = 1): projected trial m = P(base - alpha*direction).
 * vp and vs are clamped cell by cell to their bounds; every other check of
 * trial_from_base is kept, a violation still invalidates the whole trial.
 * On success the FP32 trial is written to the material and, with s the
 * executed step (stored trial minus base), gts = sum g_raw*s over the given
 * gradient fields, changed = cells with s != 0, clamped = clamped values
 * (all local to this rank).  H-1: *vpvs = 1 if a cell of the projected FP32
 * trial violates vp > 0, vs > 0, vp/vs > 2/sqrt(3); such a trial is invalid
 * like one that violates the rho or Q checks.  Every cell is checked, so
 * *vpvs is set also when another check fails. */
static int trial_projected(struct matPSV *material,float ***base,
                           float ***direction,float ***gradient,double alpha,
                           double *gts,long *changed,long *clamped,int *vpvs){
    int i,j,k,other=0;
    double value[EXACT_FIELDS];
    *gts=0.0; *changed=0; *clamped=0; *vpvs=0;
    for(i=1;i<=NX;i++) for(j=1;j<=NY;j++){
        /* fixed cells are neither projected nor checked */
        if(fixed_cell(j,i)) continue;
        for(k=0;k<EXACT_FIELDS;k++)
            value[k]=(double)base[k][j][i]-alpha*(double)direction[k][j][i];
        if(!isfinite(value[EXACT_VP]) || !isfinite(value[EXACT_VS])){ other=1; continue; }
        value[EXACT_VP]=visco_psv_exact_bounds_project(value[EXACT_VP],VPLOWERLIM,VPUPPERLIM,NULL);
        value[EXACT_VS]=visco_psv_exact_bounds_project(value[EXACT_VS],VSLOWERLIM,VSUPPERLIM,NULL);
        if(!isfinite(value[EXACT_RHO]) || value[EXACT_RHO]<RHOLOWERLIM || value[EXACT_RHO]>RHOUPPERLIM ||
           !isfinite(value[EXACT_QP]) || value[EXACT_QP]<=0.0 ||
           !isfinite(value[EXACT_QS]) || value[EXACT_QS]<=0.0 ||
           (QSLOWERLIM>0.0 && (value[EXACT_QP]<QSLOWERLIM || value[EXACT_QS]<QSLOWERLIM)) ||
           (QSUPPERLIM>0.0 && (value[EXACT_QP]>QSUPPERLIM || value[EXACT_QS]>QSUPPERLIM)))
            other=1;
        /* H-1 on the values that would be stored */
        if(!visco_psv_exact_bounds_admissible((float)value[EXACT_VP],(float)value[EXACT_VS]))
            *vpvs=1;
    }
    if(other || *vpvs) return 0;
    for(i=1;i<=NX;i++) for(j=1;j<=NY;j++){
        float trial[EXACT_FIELDS];
        int moved=0;
        if(fixed_cell(j,i)) continue;
        for(k=0;k<EXACT_FIELDS;k++)
            value[k]=(double)base[k][j][i]-alpha*(double)direction[k][j][i];
        value[EXACT_VP]=visco_psv_exact_bounds_project(value[EXACT_VP],VPLOWERLIM,VPUPPERLIM,clamped);
        value[EXACT_VS]=visco_psv_exact_bounds_project(value[EXACT_VS],VSLOWERLIM,VSUPPERLIM,clamped);
        for(k=0;k<EXACT_FIELDS;k++){
            double s;
            trial[k]=(float)value[k];
            s=(double)trial[k]-(double)base[k][j][i];
            if(s!=0.0) moved=1;
            if(gradient[k]) *gts+=(double)gradient[k][j][i]*s;
        }
        if(moved) (*changed)++;
        material->ppi[j][i]=trial[EXACT_VP];
        material->pu[j][i]=trial[EXACT_VS];
        material->prho[j][i]=trial[EXACT_RHO];
        material->pqp[j][i]=trial[EXACT_QP];
        material->pqs[j][i]=trial[EXACT_QS];
    }
    return 1;
}

/* PSV-P-2b (Owner decision 2026-11-28, "Ja, abweisen"): with OPT_BOUNDS = 1
 * the start model must satisfy the H-1 condition (vp > 0, vs > 0,
 * vp/vs > 2/sqrt(3)) with the rule of the trial check, in the same cells
 * (i = 1..NX, j = 1..NY of every rank, the CPML frame included).  The
 * decision is collective over SHOT_COMM and is taken before stage 1; a
 * violation rejects the run with the number of violating cells, of those
 * with vs = 0, and the first violating cell (global index
 * (gj - 1)*NXG + (gi - 1)).  With OPT_BOUNDS = 0 nothing is checked. */
void visco_psv_exact_check_start_model(float **vp,float **vs){
    long local[2]={0,0},global[2],first=LONG_MAX,first_global;
    int i,j;
    if(OPT_BOUNDS!=1) return;
    for(i=1;i<=NX;i++) for(j=1;j<=NY;j++){
        long index;
        if(fixed_cell(j,i)) continue;
        if(visco_psv_exact_bounds_admissible(vp[j][i],vs[j][i])) continue;
        index=(long)(j+POS[2]*NY-1)*(long)NXG+(long)(i+POS[1]*NX-1);
        local[0]++;
        if(vs[j][i]==0.0f) local[1]++;
        if(index<first) first=index;
    }
    MPI_Allreduce(local,global,2,MPI_LONG,MPI_SUM,SHOT_COMM);
    if(global[0]==0) return;
    MPI_Allreduce(&first,&first_global,1,MPI_LONG,MPI_MIN,SHOT_COMM);
    if(first==first_global){
        long gi=first_global%NXG+1,gj=first_global/NXG+1;
        int li=(int)(gi-(long)POS[1]*NX),lj=(int)(gj-(long)POS[2]*NY);
        printf(" Exact visco PSV FWI: the start model violates vp > 0, vs > 0, vp/vs > 2/sqrt(3) in %ld cells (%ld of them with vs = 0); first violating cell: global index %ld, gi %ld, gj %ld, vp %.9g, vs %.9g.\n",
               global[0],global[1],first_global,gi,gj,(double)vp[lj][li],(double)vs[lj][li]);
        fflush(stdout);
    }
    MPI_Barrier(SHOT_COMM);
    err(" Exact visco PSV FWI (OPT_BOUNDS = 1): the start model violates the vp/vs condition of H-1 (vp > 0, vs > 0, vp/vs > 2/sqrt(3)) and is rejected before stage 1. Models with vs = 0 (water, acoustic cells) cannot be inverted with OPT_BOUNDS = 1. ");
}

static void restore_base(struct matPSV *material,float ***base,
                         const struct q_tau_mapping *mapping){
    copy_field(base[EXACT_VP],material->ppi);
    copy_field(base[EXACT_VS],material->pu);
    copy_field(base[EXACT_RHO],material->prho);
    copy_field(base[EXACT_QP],material->pqp);
    copy_field(base[EXACT_QS],material->pqs);
    rebuild_tau(material,mapping);
}

static void refresh_material(struct matPSV *material,
                             const struct q_tau_mapping *mapping){
    if(psv_topo_c1_fwi_active()) return;   /* P6-C1 derives nothing here */
    rebuild_tau(material,mapping);
    matcopy_PSV(material->prho,material->ppi,material->pu,
                material->ptaus,material->ptaup);
    MPI_Barrier(SHOT_COMM);
    av_mue(material->pu,material->puipjp,material->prho);
    av_rho(material->prho,material->prip,material->prjp);
    av_tau(material->ptaus,material->ptausipjp);
    prepare_update_s_visc_PSV(material->etajm,material->etaip,material->peta,
                              material->fipjp,material->pu,material->puipjp,
                              material->ppi,material->prho,material->ptaus,
                              material->ptaup,material->ptausipjp,material->f,
                              material->g,material->bip,material->bjm,
                              material->cip,material->cjm,material->dip,
                              material->d,material->e);
}

static int forced_invalid_rank(void){
    const char *value=getenv("DENISE_PSV_EXACT_TEST_INVALID_TRIAL_RANK");
    char *end;
    long rank;
    if(!value || !*value) return -1;
    rank=strtol(value,&end,10);
    if(*end!='\0' || rank<0 || rank>=NPROCX*NPROCY)
        err(" DENISE_PSV_EXACT_TEST_INVALID_TRIAL_RANK is invalid. ");
    return (int)rank;
}

static void persist_one(const char *prefix,const char *suffix,float **field){
    char filename[STRING_SIZE*2],local[STRING_SIZE*2];
    snprintf(filename,sizeof(filename),"%s.%s",prefix,suffix);
    writemod(filename,field,3);
    MPI_Barrier(SHOT_COMM);
    if(MYID_SHOT==0) mergemod(filename,3);
    MPI_Barrier(SHOT_COMM);
    snprintf(local,sizeof(local),"%s.%i.%i",filename,POS[1],POS[2]);
    remove(local);
}

static void persist_model(const char *prefix,struct matPSV *material){
    persist_one(prefix,"vp",material->ppi);
    persist_one(prefix,"vs",material->pu);
    persist_one(prefix,"rho",material->prho);
    if(psv_topo_c1_fwi_active()) return;   /* P6-C1: elastic, no Q files */
    persist_one(prefix,"qp",material->pqp);
    persist_one(prefix,"qs",material->pqs);
}

static void write_named_values(FILE *report,const char *name,
                               const double value[EXACT_FIELDS]){
    int k;
    fprintf(report,"  \"%s\": {",name);
    for(k=0;k<EXACT_FIELDS;k++)
        fprintf(report,"\"%s\": %.17g%s",field_name[k],value[k],
                k+1<EXACT_FIELDS?", ":"},\n");
}

static void write_named_ranks(FILE *report,const char *name,
                              const int value[EXACT_FIELDS]){
    int k;
    fprintf(report,"  \"%s\": {",name);
    for(k=0;k<EXACT_FIELDS;k++)
        fprintf(report,"\"%s\": %d%s",field_name[k],value[k],
                k+1<EXACT_FIELDS?", ":"},\n");
}

/* P-2b messages of a failed projected line search, unchanged in wording
 * and order (moved here from the active step by P-2c). */
static void p2b_line_search_failure(int vpvs_trials,int trial_count,
        int valid_trials,int moved_trials,int descending_trials){
    if(OPT_BOUNDS==1 && vpvs_trials==trial_count){
        if(MYID_SHOT==0)
            fprintf(stderr," Exact visco PSV projected line search: %d of %d trials violate vp > 0, vs > 0, vp/vs > 2/sqrt(3); no trial forward was run.\n",
                    vpvs_trials,trial_count);
        err(" Exact visco PSV projected line search: every trial violates the vp/vs condition (vp > 0, vs > 0, vp/vs > 2/sqrt(3), Owner decision H-1) in at least one cell. ");
    }
    if(OPT_BOUNDS==1){
        switch(visco_psv_exact_bounds_failure(valid_trials,moved_trials,
                                              descending_trials)){
        case VISCO_PSV_EXACT_BOUNDS_FAIL_STATIONARY:
            err(" Exact visco PSV projected line search: stationary under the bounds (no valid trial changes the model). ");
            break;
        case VISCO_PSV_EXACT_BOUNDS_FAIL_NO_DESCENT:
            err(" Exact visco PSV projected line search: no descent direction (g_raw.s >= 0 for every trial that changes the model). ");
            break;
        case VISCO_PSV_EXACT_BOUNDS_FAIL_ARMIJO:
            err(" Exact visco PSV projected line search: no trial satisfied the Armijo condition. ");
            break;
        default: break;
        }
    }
    err(" Exact visco PSV line search found no strictly descending valid Trial. ");
}

/* ---- PSV-P-2c: initial step history and named stage ends. */
static int p2c_stage=-1;
static double p2c_previous_alpha=0.0;
static int p2c_ended=0;
static int *p2c_states=NULL,*p2c_subcases=NULL,p2c_nstates=0;
static long p2c_pairs_stored=0,p2c_pairs_skipped=0,p2c_fallbacks=0;
/* PSV-PRO-01: J(k) of the stage, the stop flag of the last step, and
 * whether any stage ran with PRO > 0 (for the summary, Owner decision E4). */
static struct fwi_misfit_history pro_history;
static int pro_converged=0,pro_seen=0;

int visco_psv_exact_p2c_active(void){
    return OPT_ALPHA_ADAPT==1 || OPT_LS_FAIL_NEXT_STAGE==1;
}

/* PSV-PRO-01 E3: PRO <= 0 switches the rule off. */
static int pro_rule_active(void){
    return PRO>0.0f;
}

void visco_psv_exact_stage_end_line(int stage,int iter,int state,int subcase){
    /* E4: stage lines with P-2c on or with PRO > 0 in the stage */
    if(!(visco_psv_exact_p2c_active() || pro_rule_active()) || MYID_SHOT!=0) return;
    printf("Exact PSV stage end: stage %d iteration %d state %s subcase %s\n",
           stage,iter,visco_psv_exact_stage_state_name(state),
           visco_psv_exact_stop_name(subcase));
    fflush(stdout);
}

static void p2c_record(int stage,int state,int subcase){
    if(stage<1) return;
    if(stage>p2c_nstates){
        int k,*s=realloc(p2c_states,(size_t)stage*sizeof(int));
        int *u;
        if(!s) err(" Exact visco PSV stage-state allocation failed. ");
        p2c_states=s;
        u=realloc(p2c_subcases,(size_t)stage*sizeof(int));
        if(!u) err(" Exact visco PSV stage-state allocation failed. ");
        p2c_subcases=u;
        for(k=p2c_nstates;k<stage;k++){ s[k]=VISCO_PSV_EXACT_STAGE_RUNNING; u[k]=0; }
        p2c_nstates=stage;
    }
    p2c_states[stage-1]=state;
    p2c_subcases[stage-1]=subcase;
}

int visco_psv_exact_stage_ended(void){
    return p2c_ended;
}

/* PSV-PRO-01: 1 if the last accepted step ended the stage by the PRO rule;
 * its model is written, the caller records the misfit row and moves on. */
int visco_psv_exact_stage_converged(void){
    return pro_converged;
}

/* End-of-run summary (P-2c active or PRO > 0 in some stage, PSV-PRO-01 E4):
 * one line per stage; a run with a
 * LINESEARCH_FAILED stage ends with an error (Owner decision 2026-11-29). */
void visco_psv_exact_stage_summary(int stagemax){
    int s,failed=0;
    char text[STRING_SIZE];
    if(!visco_psv_exact_p2c_active() && !pro_seen) return;
    for(s=1;s<=stagemax;s++){
        int state=s<=p2c_nstates?p2c_states[s-1]:VISCO_PSV_EXACT_STAGE_RUNNING;
        int sub=s<=p2c_nstates?p2c_subcases[s-1]:0;
        if(visco_psv_exact_stage_is_failure(state)) failed++;
        if(MYID_SHOT==0)
            printf("Exact PSV stage summary: stage %d state %s subcase %s\n",s,
                   visco_psv_exact_stage_state_name(state),visco_psv_exact_stop_name(sub));
    }
    if(MYID_SHOT==0) fflush(stdout);
    if(failed){
        snprintf(text,sizeof(text)," Exact visco PSV FWI: %d of %d stages ended in LINESEARCH_FAILED (OPT_LS_FAIL_NEXT_STAGE = 1); every model is written, but the run is not successful. ",
                 failed,stagemax);
        err(text);
    }
}

/* PSV-OPT-WERKZEUGE-01 W3: records the trial in the parabola state and
 * sets the next alpha; 0 if the search ends. */
static int w3_step(struct visco_psv_exact_ls_parabola *w3,double *alpha,
                   int evaluated,double objective,int accepted){
    double next=0.0;
    if(!visco_psv_exact_ls_parabola_next(w3,*alpha,evaluated,objective,
                                         accepted,&next)) return 0;
    *alpha=next;
    return 1;
}

double visco_psv_exact_active_step(
        const struct visco_psv_exact_fwi_request *request){
    struct matPSV *material=request->material;
    struct fwiPSV *fwi=request->fwi;
    struct q_tau_mapping mapping;
    float **base[EXACT_FIELDS],**direction[EXACT_FIELDS],**gradient[EXACT_FIELDS];
    double model_max[EXACT_FIELDS],gradient_max[EXACT_FIELDS];
    double alpha,divisor,objective,accepted_objective=-1.0;
    double update_norm[EXACT_FIELDS]={0.0,0.0,0.0,0.0,0.0};
    double local_norm[EXACT_FIELDS]={0.0,0.0,0.0,0.0,0.0};
    double *trial_alpha,*trial_objective;
    double base_min,base_max,alpha_min,alpha_max,objective_min,objective_max;
    int model_owner[EXACT_FIELDS],gradient_owner[EXACT_FIELDS];
    int *trial_valid,*trial_decision,*trial_forward,*invalid_rank_count;
    int active[EXACT_FIELDS],i,j,k,trial_count=0,accepted=0,max_trials;
    int local_valid,global_valid,local_decision,decision_min,decision_max;
    int forward_count=0,forward_min,forward_max,invalid_rank;
    /* P-2b.2 bookkeeping (OPT_BOUNDS = 1) */
    double *trial_gts=NULL,local_gts=0.0,gts=0.0;
    long *trial_changed=NULL,*trial_clamped=NULL,local_changed=0,changed=0;
    long local_clamped=0,clamped=0;
    int local_vpvs=0,*trial_vpvs=NULL,vpvs_trials=0;
    float **raw_active[EXACT_FIELDS];
    int valid_trials=0,moved_trials=0,descending_trials=0;
    double update_share[3]={0.0,0.0,0.0};   /* P-2b diagnostics (D3) */
    int finite_local,finite_min,finite_max;
    char report_path[STRING_SIZE*2],prefix[STRING_SIZE*2];
    struct visco_psv_exact_direction_report p2;
    int p2_enabled=visco_psv_exact_direction_enabled();
    FILE *report;
    /* PSV-P-2c */
    int p2c=visco_psv_exact_p2c_active();
    int stage_end=VISCO_PSV_EXACT_STAGE_RUNNING,stop_sub=0,abort_after=0;
    /* PSV-PRO-01 */
    int pro_on=pro_rule_active();
    double pro_decrease=NAN;
    double alpha_start,local_rel[2]={0.0,0.0},max_rel[2]={0.0,0.0};
    /* PSV-OPT-WERKZEUGE-01 W3 */
    struct visco_psv_exact_ls_parabola w3;
    int w3_on=(OPT_LS_PARABOLA==1);
    /* P6-C1-GRADIENT-01: elastic, so Q is a constant inside its limits that
     * nothing reads or writes */
    int c1=psv_topo_c1_fwi_active();
    struct matPSV elastic;

    if(!request || !(c1 || visco_psv_exact_supported()))
        err(" Exact visco PSV active step called outside its verified configuration. ");
    if(c1){
        float q=QSLOWERLIM>0.0f?QSLOWERLIM:(QSUPPERLIM>0.0f?QSUPPERLIM:1.0f);
        elastic=*material;
        elastic.pqp=matrix(1,NY,1,NX);
        elastic.pqs=matrix(1,NY,1,NX);
        for(i=1;i<=NX;i++) for(j=1;j<=NY;j++) elastic.pqp[j][i]=elastic.pqs[j][i]=q;
        material=&elastic;
    } else {
        init_q_tau_mapping(&mapping,Q_PARAMETERIZATION_MODE,1,FL,
                           Q_APPROX_FMIN,Q_APPROX_FMAX,Q_APPROX_DF);
    }
    p2c_ended=0;
    pro_converged=0;
    if(pro_on) pro_seen=1;
    if(request->iter==1 || request->stage!=p2c_stage){
        p2c_stage=request->stage;
        p2c_previous_alpha=0.0;          /* stage start: EPS_SCALE */
        p2c_pairs_stored=p2c_pairs_skipped=p2c_fallbacks=0;
        memset(&pro_history,0,sizeof(pro_history));   /* PSV-PRO-01 */
    }
    gradient[EXACT_VP]=fwi->waveconv;
    gradient[EXACT_VS]=fwi->waveconv_u;
    gradient[EXACT_RHO]=fwi->waveconv_rho;
    gradient[EXACT_QP]=fwi->waveconv_qp_exact;
    gradient[EXACT_QS]=fwi->waveconv_qs_exact;
    active[EXACT_VP]=request->iter>=INV_VP_ITER;
    active[EXACT_VS]=request->iter>=INV_VS_ITER;
    active[EXACT_RHO]=request->iter>=INV_RHO_ITER;
    active[EXACT_QP]=active[EXACT_QS]=request->iter>=INV_QS_ITER;
    for(k=0;k<EXACT_FIELDS;k++){
        base[k]=matrix(1,NY,1,NX);
        direction[k]=matrix(1,NY,1,NX);
    }
    copy_field(material->ppi,base[EXACT_VP]);
    copy_field(material->pu,base[EXACT_VS]);
    copy_field(material->prho,base[EXACT_RHO]);
    copy_field(material->pqp,base[EXACT_QP]);
    copy_field(material->pqs,base[EXACT_QS]);

    global_maxima(base,model_max,model_owner);
    global_maxima(gradient,gradient_max,gradient_owner);
    /* PSV-P-5, P6-C1: the fixed cells take no part in the scaling */
    if(psv_fluid_contact_seafloor_row()>0 || c1){
        solid_maxima(base,model_max);
        solid_maxima(gradient,gradient_max);
    }
    if(c1) model_max[EXACT_QP]=model_max[EXACT_QS]=0.0;
    for(k=0;k<EXACT_FIELDS;k++){
        if(active[k] && (!(gradient_max[k]>0.0) || !isfinite(gradient_max[k]))){
            visco_psv_exact_stage_end_line(request->stage,request->iter,
                VISCO_PSV_EXACT_STAGE_NUMERICAL_ERROR,VISCO_PSV_EXACT_STOP_NONFINITE);
            err(" Exact visco PSV active physical gradient is zero or non-finite. ");
        }
        if(p2_enabled) continue;
        for(i=1;i<=NX;i++) for(j=1;j<=NY;j++)
            direction[k][j][i]=(active[k] && !fixed_cell(j,i))
                ? (float)(gradient[k][j][i]*model_max[k]/gradient_max[k]):0.0f;
    }
    /* PSV-P-2: masked, scaled direction; the raw gradient is only read. */
    if(p2_enabled)
        visco_psv_exact_direction_build(gradient,base,active,direction,
                                        request,&p2);
    if(p2_enabled && p2.stop_state){   /* P-2c: stage ended before any trial */
        stage_end=p2.stop_state;
        stop_sub=p2.stop_subcase;
    }
    MPI_Allreduce(&request->base_objective,&base_min,1,MPI_DOUBLE,MPI_MIN,SHOT_COMM);
    MPI_Allreduce(&request->base_objective,&base_max,1,MPI_DOUBLE,MPI_MAX,SHOT_COMM);
    if(base_min!=base_max) err(" Exact visco PSV base-objective consensus failed. ");

    max_trials=STEPMAX>0?STEPMAX+1:8;
    trial_alpha=calloc((size_t)max_trials,sizeof(double));
    trial_objective=calloc((size_t)max_trials,sizeof(double));
    trial_valid=calloc((size_t)max_trials,sizeof(int));
    trial_decision=calloc((size_t)max_trials,sizeof(int));
    trial_forward=calloc((size_t)max_trials,sizeof(int));
    invalid_rank_count=calloc((size_t)max_trials,sizeof(int));
    trial_gts=calloc((size_t)max_trials,sizeof(double));
    trial_changed=calloc((size_t)max_trials,sizeof(long));
    trial_clamped=calloc((size_t)max_trials,sizeof(long));
    trial_vpvs=calloc((size_t)max_trials,sizeof(int));
    if(!trial_alpha || !trial_objective || !trial_valid || !trial_decision ||
       !trial_forward || !invalid_rank_count || !trial_gts || !trial_changed ||
       !trial_clamped || !trial_vpvs)
        err(" Exact visco PSV line-search allocation failed. ");
    for(k=0;k<EXACT_FIELDS;k++) raw_active[k]=active[k]?gradient[k]:NULL;
    invalid_rank=forced_invalid_rank();
    alpha=EPS_SCALE>0.0?EPS_SCALE:0.01;
    if(OPT_ALPHA_ADAPT==1)   /* P-2c: records 130/131 with the SH meaning */
        alpha=visco_psv_exact_ls_initial_alpha(EPS_SCALE,1,OPT_ALPHA_ADAPT_FACTOR,
                                               request->iter,p2c_previous_alpha);
    alpha_start=alpha;
    divisor=SCALEFAC>1.0?SCALEFAC:2.0;
    if(w3_on) visco_psv_exact_ls_parabola_begin(&w3,base_max,divisor);
    for(k=0;k<max_trials && !stage_end;k++){
        MPI_Allreduce(&alpha,&alpha_min,1,MPI_DOUBLE,MPI_MIN,SHOT_COMM);
        MPI_Allreduce(&alpha,&alpha_max,1,MPI_DOUBLE,MPI_MAX,SHOT_COMM);
        if(alpha_min!=alpha_max) err(" Exact visco PSV alpha consensus failed. ");
        trial_alpha[trial_count]=alpha;
        if(OPT_BOUNDS==1)
            local_valid=trial_projected(material,base,direction,raw_active,alpha,
                                        &local_gts,&local_changed,&local_clamped,
                                        &local_vpvs);
        else
            local_valid=trial_from_base(material,base,direction,alpha);
        /* P6-C1: soil and time step rule of the curvilinear grid */
        if(c1 && local_valid) local_valid=psv_topo_c1_trial_valid(material);
        if(OPT_BOUNDS==1){   /* H-1: collective over all ranks of SHOT_COMM */
            MPI_Allreduce(&local_vpvs,&trial_vpvs[trial_count],1,MPI_INT,MPI_MAX,SHOT_COMM);
            if(trial_vpvs[trial_count]) vpvs_trials++;
        }
        if(k==0 && MYID_SHOT==invalid_rank) local_valid=0;
        MPI_Allreduce(&local_valid,&global_valid,1,MPI_INT,MPI_MIN,SHOT_COMM);
        i=local_valid?0:1;
        MPI_Allreduce(&i,&invalid_rank_count[trial_count],1,MPI_INT,MPI_SUM,SHOT_COMM);
        trial_valid[trial_count]=global_valid;
        if(!global_valid){
            local_decision=0;
            MPI_Allreduce(&local_decision,&decision_min,1,MPI_INT,MPI_MIN,SHOT_COMM);
            MPI_Allreduce(&local_decision,&decision_max,1,MPI_INT,MPI_MAX,SHOT_COMM);
            if(decision_min!=decision_max)
                err(" Exact visco PSV invalid-trial decision consensus failed. ");
            trial_objective[trial_count]=-1.0;
            trial_count++;
            if(w3_on){ if(!w3_step(&w3,&alpha,0,0.0,0)) break; continue; }
            alpha/=divisor;
            continue;
        }
        if(OPT_BOUNDS==1){
            /* executed step of the projected trial: a trial that changes
             * nothing is no step, one with g_raw.s >= 0 does not descend;
             * neither is evaluated */
            valid_trials++;
            MPI_Allreduce(&local_gts,&gts,1,MPI_DOUBLE,MPI_SUM,SHOT_COMM);
            MPI_Allreduce(&local_changed,&changed,1,MPI_LONG,MPI_SUM,SHOT_COMM);
            MPI_Allreduce(&local_clamped,&clamped,1,MPI_LONG,MPI_SUM,SHOT_COMM);
            trial_gts[trial_count]=gts;
            trial_changed[trial_count]=changed;
            trial_clamped[trial_count]=clamped;
            i=visco_psv_exact_bounds_trial(changed,gts);
            if(i!=VISCO_PSV_EXACT_BOUNDS_NO_STEP) moved_trials++;
            if(i==VISCO_PSV_EXACT_BOUNDS_EVALUATE) descending_trials++;
            if(i!=VISCO_PSV_EXACT_BOUNDS_EVALUATE){
                trial_objective[trial_count]=-1.0;
                trial_count++;
                if(w3_on){ if(!w3_step(&w3,&alpha,0,0.0,0)) break; continue; }
                alpha/=divisor;
                continue;
            }
        }
        /* obj_psv performs matcopy_PSV, av_mue, av_rho, av_tau and
         * prepare_update_s_visc_PSV before the distributed trial forward. */
        rebuild_tau(material,&mapping);
        objective=obj_psv(request->wave,request->pml,material,fwi,request->mpi,
                          request->seis,request->data,request->acquisition,
                          request->hc,request->nsrc,request->nsrc_loc,
                          request->nsrc_glob,request->ntr,request->ntr_glob,
                          request->ns,2,request->iter,request->Ws,request->Wr,
                          request->hin,request->DTINV_help,(float)alpha,
                          request->req_send,request->req_rec);
        forward_count++;
        trial_forward[trial_count]=1;
        trial_objective[trial_count]=objective;
        finite_local=isfinite(objective)?1:0;
        MPI_Allreduce(&finite_local,&finite_min,1,MPI_INT,MPI_MIN,SHOT_COMM);
        MPI_Allreduce(&finite_local,&finite_max,1,MPI_INT,MPI_MAX,SHOT_COMM);
        if(finite_min!=finite_max)
            err(" Exact visco PSV objective finiteness consensus failed. ");
        if(finite_min){
            MPI_Allreduce(&objective,&objective_min,1,MPI_DOUBLE,MPI_MIN,SHOT_COMM);
            MPI_Allreduce(&objective,&objective_max,1,MPI_DOUBLE,MPI_MAX,SHOT_COMM);
            if(objective_min!=objective_max)
                err(" Exact visco PSV objective consensus failed. ");
        }
        if(OPT_BOUNDS==1)   /* Armijo condition on the executed step (D1) */
            local_decision=finite_min &&
                           visco_psv_exact_bounds_accept(objective,base_max,gts);
        else
            local_decision=finite_min && objective<base_max;
        MPI_Allreduce(&local_decision,&decision_min,1,MPI_INT,MPI_MIN,SHOT_COMM);
        MPI_Allreduce(&local_decision,&decision_max,1,MPI_INT,MPI_MAX,SHOT_COMM);
        if(decision_min!=decision_max)
            err(" Exact visco PSV acceptance-decision consensus failed. ");
        trial_decision[trial_count]=decision_min;
        trial_count++;
        if(w3_on){
            /* W3: an accepted trial does not end the search by itself */
            if(!w3_step(&w3,&alpha,finite_min,objective,decision_min)) break;
            continue;
        }
        if(decision_min){
            accepted=1;
            accepted_objective=objective;
            break;
        }
        alpha/=divisor;
    }
    if(w3_on && !stage_end && w3.best>=0){
        /* W3: the accepted trial with the smallest objective.  Its model is
         * built again from the base with the same rule (deterministic). */
        alpha=w3.alpha[w3.best];
        accepted=1;
        accepted_objective=w3.objective[w3.best];
        local_valid=trial_projected(material,base,direction,raw_active,alpha,
                                    &local_gts,&local_changed,&local_clamped,
                                    &local_vpvs);
        MPI_Allreduce(&local_valid,&global_valid,1,MPI_INT,MPI_MIN,SHOT_COMM);
        if(!global_valid)
            err(" Exact visco PSV FWI: the selected trial of the parabolic line search could not be rebuilt. ");
        if(MYID_SHOT==0)
            printf("Exact PSV parabolic line search: stage %d iteration %d trials %d selected %d alpha %.9e objective %.17g vertex trial %d\n",
                   request->stage,request->iter,w3.count,w3.best+1,alpha,
                   accepted_objective,visco_psv_exact_ls_parabola_vertex_trial(&w3));
    }
    if(!accepted && !stage_end){
        restore_base(material,base,&mapping);
        if(!p2c)
            p2b_line_search_failure(vpvs_trials,trial_count,valid_trials,
                                    moved_trials,descending_trials);
        /* P-2c: name the state; record 137 = 1 ends only the stage */
        stage_end=visco_psv_exact_ls_failure_state(vpvs_trials,trial_count,
                valid_trials,moved_trials,descending_trials,&stop_sub);
        abort_after=!visco_psv_exact_stage_continues(stage_end,OPT_LS_FAIL_NEXT_STAGE);
    }
    if(p2c && p2_enabled && p2.lbfgs){
        if(p2.lbfgs_pair==1) p2c_pairs_stored++;
        if(p2.lbfgs_pair==2) p2c_pairs_skipped++;
        if(p2.lbfgs_action==2) p2c_fallbacks++;
    }

    if(accepted){
    /* Commit collectively: physical Q stays authoritative; Tau, all five
     * model halos and all derived coefficients are rebuilt after acceptance. */
    refresh_material(material,&mapping);
    for(k=0;k<EXACT_FIELDS;k++) for(i=1;i<=NX;i++) for(j=1;j<=NY;j++){
        double difference=(double)base[k][j][i]-
            (k==EXACT_VP?material->ppi[j][i]:k==EXACT_VS?material->pu[j][i]:
             k==EXACT_RHO?material->prho[j][i]:k==EXACT_QP?material->pqp[j][i]:
             material->pqs[j][i]);
        local_norm[k]+=difference*difference;
        /* P-2c diagnostics: largest executed relative change, vp and vs */
        if(p2c && k<=EXACT_VS && base[k][j][i]!=0.0f &&
           fabs(difference)/fabs((double)base[k][j][i])>local_rel[k])
            local_rel[k]=fabs(difference)/fabs((double)base[k][j][i]);
    }
    MPI_Allreduce(local_norm,update_norm,EXACT_FIELDS,MPI_DOUBLE,MPI_SUM,SHOT_COMM);
    if(p2c) MPI_Allreduce(local_rel,max_rel,2,MPI_DOUBLE,MPI_MAX,SHOT_COMM);
    for(k=0;k<EXACT_FIELDS;k++) update_norm[k]=sqrt(update_norm[k]);
    }
    MPI_Allreduce(&forward_count,&forward_min,1,MPI_INT,MPI_MIN,SHOT_COMM);
    MPI_Allreduce(&forward_count,&forward_max,1,MPI_INT,MPI_MAX,SHOT_COMM);
    if(forward_min!=forward_max)
        err(" Exact visco PSV trial-forward-count consensus failed. ");
    if(accepted && p2c) p2c_previous_alpha=alpha;
    /* MAX_ITERATIONS is always recorded for the summary; its line and the
     * summary are printed only with P-2c on or with PRO > 0 (E4). */
    if(accepted && request->iter>=ITERMAX)
        stage_end=VISCO_PSV_EXACT_STAGE_MAX_ITERATIONS;
    /* PSV-PRO-01: J(k) = base objective over all shots of the model with
     * which iteration k started (E1), recorded after the accepted step; the
     * rule ends the stage with this model (CONVERGED before MAX_ITERATIONS).
     * A failed line search records nothing and ended the stage above. */
    if(accepted && pro_on){
        fwi_misfit_record(&pro_history,request->iter,base_max);
        if(visco_psv_exact_pro_stagnated(&pro_history,request->iter,MIN_ITER,
                                         PRO,&pro_decrease)){
            stage_end=VISCO_PSV_EXACT_STAGE_CONVERGED;
            stop_sub=VISCO_PSV_EXACT_STOP_NONE;
            pro_converged=1;
        }
    }

    if(accepted && p2_enabled && OPT_BOUNDS==1 && OPT_DIAG_OUT==1){
        visco_psv_exact_direction_update_share(base,material,request,update_share);
        if(MYID_SHOT==0){
            printf("Exact PSV update energy: stage %d iteration %d |s|^2 %.9e source zone %.6f receiver zone %.6f\n",
                   request->stage,request->iter,update_share[0],update_share[1],
                   update_share[2]);
            printf("Exact PSV vp/vs check: stage %d iteration %d rejected trials %d of %d\n",
                   request->stage,request->iter,vpvs_trials,trial_count);
        }
    }

    snprintf(prefix,sizeof(prefix),"%s_stage_%d_it_%d",INV_MODELFILE,
             request->stage,request->iter);
    if(accepted) persist_model(prefix,material);
    else prefix[0]='\0';   /* P-2c: the stage ended without a new model */
    if(MYID_SHOT==0){
        snprintf(report_path,sizeof(report_path),"%s.active_fwi.json",JACOBIAN);
        report=fopen(report_path,"w");
        if(!report) err(" Could not write exact visco PSV lifecycle report. ");
        fprintf(report,"{\n  \"decomposition\": [%d, %d],\n",NPROCX,NPROCY);
        fprintf(report,"  \"collective_communicator\": \"SHOT_COMM\",\n");
        fprintf(report,"  \"base_objective\": %.17g,\n",base_max);
        write_named_values(report,"model_maxima",model_max);
        write_named_ranks(report,"model_max_owner_ranks",model_owner);
        write_named_values(report,"gradient_maxima",gradient_max);
        write_named_ranks(report,"gradient_max_owner_ranks",gradient_owner);
        fprintf(report,"  \"trials\": [\n");
        for(k=0;k<trial_count;k++)
            fprintf(report,"    {\"alpha\": %.17g, \"valid\": %s, \"objective\": %.17g, \"accepted\": %s, \"forward_executed\": %s, \"invalid_rank_count\": %d}%s\n",
                    trial_alpha[k],trial_valid[k]?"true":"false",trial_objective[k],
                    trial_decision[k]?"true":"false",trial_forward[k]?"true":"false",
                    invalid_rank_count[k],k+1<trial_count?",":"");
        if(accepted)
            fprintf(report,"  ],\n  \"accepted_alpha\": %.17g,\n  \"accepted_objective\": %.17g,\n",alpha,accepted_objective);
        else
            fprintf(report,"  ],\n  \"accepted_alpha\": null,\n  \"accepted_objective\": null,\n");
        write_named_values(report,"update_norms",update_norm);
        fprintf(report,"  \"alphas_attempted\": %d,\n",trial_count);
        fprintf(report,"  \"trial_forwards_min\": %d,\n  \"trial_forwards_max\": %d,\n",forward_min,forward_max);
        if(p2_enabled){
            fprintf(report,"  \"p2_gp\": %.17g,\n",p2.gp);
            write_named_values(report,"p2_masked_field_maxima",p2.field_max);
            write_named_values(report,"p2_masked_model_maxima",p2.model_max);
            fprintf(report,"  \"p2_first_trial_accepted\": %s,\n",
                    trial_count==1 && accepted?"true":"false");
            if(OPT_BOUNDS==1){
                fprintf(report,"  \"p2b_projected_line_search\": {\"armijo_c1\": %.17g, \"trials\": [",
                        VISCO_PSV_EXACT_BOUNDS_C1);
                for(k=0;k<trial_count;k++)
                    fprintf(report,"{\"gts\": %.17g, \"changed_cells\": %ld, \"clamped_values\": %ld, \"vpvs_violation\": %s}%s",
                            trial_gts[k],trial_changed[k],trial_clamped[k],
                            trial_vpvs[k]?"true":"false",
                            k+1<trial_count?", ":"");
                fprintf(report,"], \"vpvs_rejected_trials\": %d},\n",vpvs_trials);
            }
            if(w3_on)
                fprintf(report,"  \"w3_parabola\": {\"trials\": %d, \"selected_trial\": %d, \"vertex_trial\": %d, \"enlargement_factor\": %.17g},\n",
                        w3.count,w3.best>=0?w3.best+1:0,
                        visco_psv_exact_ls_parabola_vertex_trial(&w3),divisor);
            if(OPT_STEP_SCALING==4)
                fprintf(report,"  \"w4_class_ratio\": {\"vp\": %.17g, \"vs\": %.17g},\n",
                        p2.class_ratio[0],p2.class_ratio[1]);
            if(p2.lbfgs && OPT_STEP_SCALING==4)
                fprintf(report,"  \"w4_lbfgs_kappa\": {\"vp\": %.17g, \"vs\": %.17g},\n",
                        p2.lbfgs_kappa_class[0],p2.lbfgs_kappa_class[1]);
            if(p2.lbfgs)
                fprintf(report,"  \"p2_lbfgs\": {\"action\": %d, \"pair\": %d, \"pairs_used\": %d, \"curvature\": %.17g, \"gamma\": %.17g, \"descent\": %.17g, \"raw_descent\": %.17g, \"kappa\": %.17g},\n",
                        p2.lbfgs_action,p2.lbfgs_pair,p2.lbfgs_pairs_used,
                        p2.lbfgs_curvature,p2.lbfgs_gamma,p2.lbfgs_descent,
                        p2.lbfgs_raw_descent,p2.lbfgs_kappa);
            if(p2.lbfgs && OPT_BOUNDS==1)
                fprintf(report,"  \"p2b_lbfgs_bounds\": {\"blocked_entries\": %ld, \"restarts\": %d},\n",
                        p2.lbfgs_blocked_entries,p2.lbfgs_restarts);
            if(p2.diagnostics){
                int c;
                fprintf(report,"  \"p2b_diagnostics\": {");
                for(c=0;c<2;c++)
                    fprintf(report,"\"%s\": {\"at_lower\": %ld, \"at_upper\": %ld, \"blocked_lower\": %ld, \"blocked_upper\": %ld, \"first_blocked_lower\": %ld, \"first_blocked_upper\": %ld, \"max_residence\": %d}, ",
                            c?"vs":"vp",p2.at_bound[c][0],p2.at_bound[c][1],
                            p2.blocked[c][0],p2.blocked[c][1],
                            p2.first_blocked[c][0],p2.first_blocked[c][1],
                            p2.max_residence[c]);
                fprintf(report,"\"update_energy\": %.17g, \"source_zone_share\": %.17g, \"receiver_zone_share\": %.17g, \"zone_radius\": %.17g},\n",
                        update_share[0],update_share[1],update_share[2],
                        (double)SRTRADIUS);
            }
        }
        if(p2c){
            fprintf(report,"  \"p2c\": {\"alpha_start\": %.17g, ",alpha_start);
            if(accepted) fprintf(report,"\"accepted_alpha\": %.17g, ",alpha);
            else fprintf(report,"\"accepted_alpha\": null, ");
            fprintf(report,"\"trials\": %d, \"trial_forwards\": %d, \"vpvs_rejected_trials\": %d, ",
                    trial_count,forward_max,vpvs_trials);
            if(accepted)
                fprintf(report,"\"clamped_values\": %ld, \"max_relative_change\": {\"vp\": %.17g, \"vs\": %.17g}, ",
                        trial_clamped[w3_on?w3.best:trial_count-1],max_rel[0],max_rel[1]);
            else
                fprintf(report,"\"clamped_values\": null, \"max_relative_change\": null, ");
            fprintf(report,"\"lbfgs_pairs_stored\": %ld, \"lbfgs_pairs_skipped\": %ld, \"lbfgs_fallbacks\": %ld, ",
                    p2c_pairs_stored,p2c_pairs_skipped,p2c_fallbacks);
            if(stage_end)
                fprintf(report,"\"stage_end\": {\"state\": \"%s\", \"subcase\": \"%s\"}},\n",
                        visco_psv_exact_stage_state_name(stage_end),
                        visco_psv_exact_stop_name(stop_sub));
            else
                fprintf(report,"\"stage_end\": null},\n");
        }
        if(pro_on){
            fprintf(report,"  \"pro_rule\": {\"pro\": %.9g, \"min_iter\": %d, \"objective\": %.17g, \"recorded\": %s, ",
                    (double)PRO,MIN_ITER,base_max,accepted?"true":"false");
            if(isfinite(pro_decrease))
                fprintf(report,"\"relative_decrease\": %.17g, ",pro_decrease);
            else
                fprintf(report,"\"relative_decrease\": null, ");
            fprintf(report,"\"converged\": %s},\n",pro_converged?"true":"false");
        }
        fprintf(report,"  \"decision_consensus\": true,\n");
        fprintf(report,"  \"line_search_control_identical\": true,\n");
        fprintf(report,"  \"trial_forwards_forward_only\": true,\n");
        fprintf(report,"  \"global_field_replication\": false,\n");
        fprintf(report,"  \"persisted_prefix\": \"%s\"\n}\n",prefix);
        fclose(report);
        if(accepted)
            printf("Exact visco PSV accepted alpha %.8e: J %.12e -> %.12e\n",
                   alpha,base_max,accepted_objective);
        if(p2c)
            printf("Exact PSV line search: stage %d iteration %d alpha_start %.8e trials %d trial_forwards %d vpvs_rejected %d\n",
                   request->stage,request->iter,alpha_start,trial_count,forward_max,
                   vpvs_trials);
        if(pro_on && accepted){
            if(isfinite(pro_decrease))
                printf("Exact PSV PRO rule: stage %d iteration %d J %.17g relative_decrease %.9e PRO %.9e MIN_ITER %d stop %d\n",
                       request->stage,request->iter,base_max,pro_decrease,
                       (double)PRO,MIN_ITER,pro_converged);
            else
                printf("Exact PSV PRO rule: stage %d iteration %d J %.17g relative_decrease none PRO %.9e MIN_ITER %d stop 0\n",
                       request->stage,request->iter,base_max,(double)PRO,MIN_ITER);
        }
    }
    free(trial_alpha); free(trial_objective); free(trial_valid);
    free(trial_decision); free(trial_forward); free(invalid_rank_count);
    free(trial_gts); free(trial_changed); free(trial_clamped); free(trial_vpvs);
    for(k=0;k<EXACT_FIELDS;k++){
        free_matrix(base[k],1,NY,1,NX);
        free_matrix(direction[k],1,NY,1,NX);
    }
    if(c1){
        free_matrix(elastic.pqp,1,NY,1,NX);
        free_matrix(elastic.pqs,1,NY,1,NX);
    }
    if(stage_end){
        p2c_record(request->stage,stage_end,stop_sub);
        visco_psv_exact_stage_end_line(request->stage,request->iter,stage_end,stop_sub);
        if(abort_after)
            p2b_line_search_failure(vpvs_trials,trial_count,valid_trials,
                                    moved_trials,descending_trials);
        if(!accepted){
            p2c_ended=1;
            return base_max;
        }
    }
    return accepted_objective;
}
