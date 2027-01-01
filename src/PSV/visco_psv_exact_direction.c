/* PSV-P-2: search direction of the exact visco-PSV FWI.
 * Contract: docs/psv_p2_search_direction.md.  Everything here acts between
 * the summed raw gradient and the unchanged line search; the objective and
 * the raw gradient fields are never modified. */
#include "fd.h"
#include "visco_psv_exact_lbfgs.h"
#include "visco_psv_exact_bounds.h"
#include "visco_psv_exact_linesearch.h"
#include "visco_psv_exact_opt_tools.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>

extern int NX, NY, NXG, NYG, FW, POS[3], MYID_SHOT, ITERMAX, READREC;
extern int INV_VP_ITER, INV_VS_ITER, INV_RHO_ITER, INV_QS_ITER;
extern int OPT_STEP_SCALING, OPT_DIAG_OUT, OPT_PRECOND, OPT_ALPHA_ADAPT;
extern int OPT_LBFGS, OPT_LBFGS_M, OPT_BOUNDS, OPT_LS_FAIL_NEXT_STAGE;
extern float OPT_WEIGHT_PRIMARY, OPT_WEIGHT_RHO, OPT_WEIGHT_Q;
extern float OPT_PRECOND_EPS, DH, EPS_SCALE, OPT_ALPHA_ADAPT_FACTOR;
extern int SWS_TAPER_GRAD_VERT, SWS_TAPER_GRAD_HOR, SWS_TAPER_GRAD_SOURCES;
extern int SWS_TAPER_CIRCULAR_PER_SHOT, SWS_TAPER_FILE, SRTSHAPE, FILTSIZE;
extern float SRTRADIUS;
extern int OPT_PRECOND_REC_TERM, SWS_TAPER_GRAD_RECEIVERS, SWS_TAPER_GRAD_TOPO;
extern float RECTAPER_RADIUS, RECTAPER_FLOOR, TOPOTAPER_LENGTH;
extern float TOPOTAPER_EXP, TOPOTAPER_CLIP;
extern int OPT_LS_PARABOLA;   /* PSV-OPT-WERKZEUGE-01 record 199 */
extern int SPATFILTER;        /* P6-C1-GLAETTUNG-01, workflow columns */
extern float WD_DAMP, WD_DAMP1, FC_END;
extern float VPLOWERLIM, VPUPPERLIM, VSLOWERLIM, VSUPPERLIM;
extern char JACOBIAN[STRING_SIZE];
extern MPI_Comm SHOT_COMM;

enum { P2_VP, P2_VS, P2_RHO, P2_QP, P2_QS, P2_FIELDS };
static const char *p2_name[P2_FIELDS]={"vp","vs","rho","qp","qs"};

/* Source taper of contract 3.1 through the legacy records (D5, P-2b):
 * SWS_TAPER_CIRCULAR_PER_SHOT = 1 with SRTSHAPE = 3, radius SRTRADIUS,
 * FILTSIZE in its legacy meaning.  On this path the taper shapes the field
 * the search direction is built from; the gradient is not modified. */
#define P2_TAPER (SWS_TAPER_CIRCULAR_PER_SHOT==1)
/* PSV-OPT-WERKZEUGE-01 (docs/psv_opt_werkzeuge_01.md): W4 is the local
 * parameter scaling of OPT_STEP_SCALING = 3 with a step limit per class;
 * W1 the depth weight below the top of the solid (records 141-145). */
#define P2_SCALED (OPT_STEP_SCALING==3 || OPT_STEP_SCALING==4)
#define P2_W1 (SWS_TAPER_GRAD_TOPO==1)

/* P6-C1-GLAETTUNG-01 (docs/p6_c1_glaettung_01_contract.md): S = K^T K of
 * SH-SPATFILTER-01 in the metric, one operator per class (vp, vs), only on the
 * topography path. */
#define P2_SMOOTH (SPATFILTER!=0 && psv_topo_c1_fwi_active())
static struct visco_sh_exact_spatfilter p2_smooth[2];
static int p2_smooth_stage=-1;

int visco_psv_exact_direction_enabled(void){
    return OPT_STEP_SCALING==2 || OPT_STEP_SCALING==3 || OPT_STEP_SCALING==4;
}

/* Section 5 of the contract: collective configuration aborts.  Every rank
 * reads the same parameters, so err() is reached on all ranks alike. */
void visco_psv_exact_direction_check_config(void){
    if(SPATFILTER!=0 && !psv_topo_c1_fwi_active())
        err(" Exact visco PSV FWI: SPATFILTER must be 0; the smoothing of the search direction exists only with PSV_TOPO_C1. ");
    if(SWS_TAPER_GRAD_VERT!=0 || SWS_TAPER_GRAD_HOR!=0 ||
       SWS_TAPER_GRAD_SOURCES!=0 || SWS_TAPER_FILE!=0)
        err(" Exact visco PSV FWI: SWS_TAPER_GRAD_VERT, SWS_TAPER_GRAD_HOR, SWS_TAPER_GRAD_SOURCES and SWS_TAPER_FILE are not implemented on the exact path and must be 0; the source taper is SWS_TAPER_CIRCULAR_PER_SHOT. ");
    if(SWS_TAPER_CIRCULAR_PER_SHOT!=0 && SWS_TAPER_CIRCULAR_PER_SHOT!=1)
        err(" Exact visco PSV FWI: SWS_TAPER_CIRCULAR_PER_SHOT must be 0 or 1. ");
    if(OPT_STEP_SCALING!=0 && OPT_STEP_SCALING!=2 && OPT_STEP_SCALING!=3 &&
       OPT_STEP_SCALING!=4)
        err(" Exact visco PSV FWI: OPT_STEP_SCALING must be 0, 2, 3 or 4. ");
    if(OPT_PRECOND!=0 && OPT_PRECOND!=2)
        err(" Exact visco PSV FWI: OPT_PRECOND must be 0 or 2. ");
    if(OPT_LBFGS!=0 && OPT_LBFGS!=1)
        err(" Exact visco PSV FWI: OPT_LBFGS must be 0 or 1. ");
    if(OPT_BOUNDS!=0 && OPT_BOUNDS!=1)
        err(" Exact visco PSV FWI: OPT_BOUNDS must be 0 or 1. ");
    if(OPT_DIAG_OUT!=0 && OPT_DIAG_OUT!=1)
        err(" Exact visco PSV FWI: OPT_DIAG_OUT must be 0 or 1. ");
    if(OPT_WEIGHT_PRIMARY!=1.0f || OPT_WEIGHT_RHO!=1.0f || OPT_WEIGHT_Q!=1.0f)
        err(" Exact visco PSV FWI: OPT_WEIGHT_* are not qualified and must be 1. ");
    if(OPT_ALPHA_ADAPT!=0 && OPT_ALPHA_ADAPT!=1)
        err(" Exact visco PSV FWI: OPT_ALPHA_ADAPT must be 0 or 1. ");
    if(OPT_LS_FAIL_NEXT_STAGE!=0 && OPT_LS_FAIL_NEXT_STAGE!=1)
        err(" Exact visco PSV FWI: OPT_LS_FAIL_NEXT_STAGE must be 0 or 1. ");
    /* SH-PRECOND-TOPO-01 records 139-140 (receiver taper) exist only on the
     * exact SH path.  PSV-OPT-WERKZEUGE-01 (Owner acceptance 2026-12-11):
     * record 138 (W2) and records 141-145 (W1) are qualified on PSV too. */
    if(SWS_TAPER_GRAD_RECEIVERS!=0 || RECTAPER_RADIUS!=0.0f)
        err(" Exact visco PSV FWI: records 139-140 (SWS_TAPER_GRAD_RECEIVERS, RECTAPER_RADIUS) must be 0; the receiver taper exists only on the exact visco-SH FWI path. ");
    if(OPT_PRECOND_REC_TERM<0 || OPT_PRECOND_REC_TERM>2)
        err(" Exact visco PSV FWI: OPT_PRECOND_REC_TERM (record 138) must be 0 or 1 (receiver-sum term) or 2 (receiver-line term). ");
    if(OPT_PRECOND_REC_TERM!=0 && OPT_PRECOND!=2)
        err(" Exact visco PSV FWI: OPT_PRECOND_REC_TERM (record 138) != 0 requires OPT_PRECOND = 2. ");
    if(SWS_TAPER_GRAD_TOPO!=0 && SWS_TAPER_GRAD_TOPO!=1)
        err(" Exact visco PSV FWI: SWS_TAPER_GRAD_TOPO (record 142) must be 0 or 1. ");
    if(SWS_TAPER_GRAD_TOPO==0 && (RECTAPER_FLOOR!=0.0f || TOPOTAPER_LENGTH!=0.0f ||
       TOPOTAPER_EXP!=0.0f || TOPOTAPER_CLIP!=0.0f))
        err(" Exact visco PSV FWI: records 141 and 143-145 (RECTAPER_FLOOR, TOPOTAPER_LENGTH, TOPOTAPER_EXP, TOPOTAPER_CLIP) must be 0 unless SWS_TAPER_GRAD_TOPO = 1. ");
    if(P2_W1){
        if(!visco_psv_exact_direction_enabled())
            err(" Exact visco PSV FWI: SWS_TAPER_GRAD_TOPO = 1 requires OPT_STEP_SCALING = 2, 3 or 4. ");
        if(!isfinite(TOPOTAPER_LENGTH) || TOPOTAPER_LENGTH<DH)
            err(" Exact visco PSV FWI: TOPOTAPER_LENGTH (record 143) must be finite and >= DH. ");
        if(!isfinite(RECTAPER_FLOOR) || !(RECTAPER_FLOOR>0.0f) || !(RECTAPER_FLOOR<1.0f))
            err(" Exact visco PSV FWI: RECTAPER_FLOOR (record 141) must be finite, > 0 and < 1 (the zone below the top of the solid is damped, not masked). ");
        if(!isfinite(TOPOTAPER_EXP) || TOPOTAPER_EXP<0.0f)
            err(" Exact visco PSV FWI: TOPOTAPER_EXP (record 144) must be finite and >= 0 (0 = no depth gain). ");
        if(TOPOTAPER_EXP>0.0f && (!isfinite(TOPOTAPER_CLIP) || !(TOPOTAPER_CLIP>=TOPOTAPER_LENGTH)))
            err(" Exact visco PSV FWI: TOPOTAPER_CLIP (record 145) must be finite and >= TOPOTAPER_LENGTH. ");
        if(TOPOTAPER_EXP==0.0f && TOPOTAPER_CLIP!=0.0f)
            err(" Exact visco PSV FWI: TOPOTAPER_CLIP (record 145) must be 0 when TOPOTAPER_EXP = 0. ");
    }
    if(OPT_LS_PARABOLA!=0 && OPT_LS_PARABOLA!=1)
        err(" Exact visco PSV FWI: OPT_LS_PARABOLA (record 199) must be 0 or 1. ");
    if(OPT_LS_PARABOLA==1 && OPT_BOUNDS!=1)
        err(" Exact visco PSV FWI: OPT_LS_PARABOLA = 1 requires OPT_BOUNDS = 1 (projected line search). ");
    if((OPT_STEP_SCALING==4 || OPT_PRECOND_REC_TERM!=0 || P2_W1 || OPT_LS_PARABOLA!=0) &&
       getenv("DENISE_PSV_BACKEND") && strcmp(getenv("DENISE_PSV_BACKEND"),"cuda")==0)
        err(" Exact visco PSV FWI: OPT_STEP_SCALING = 4 and records 138, 141-145 and 199 (PSV-OPT-WERKZEUGE-01) are not qualified on the CUDA backend (DENISE_PSV_BACKEND=cuda); use the CPU backend. ");
    if((OPT_PRECOND!=0 || OPT_LBFGS!=0 || P2_TAPER || OPT_DIAG_OUT!=0 ||
        OPT_BOUNDS!=0) && !visco_psv_exact_direction_enabled())
        err(" Exact visco PSV FWI: OPT_PRECOND, OPT_LBFGS, SWS_TAPER_CIRCULAR_PER_SHOT, OPT_DIAG_OUT and OPT_BOUNDS require OPT_STEP_SCALING = 2 or 3, or 4 (per-class scaling). ");
    /* PSV-P-2c (Owner decision 2026-11-29): records 130/131 with the SH
     * meaning and record 137, only on the projected line search */
    if((OPT_ALPHA_ADAPT==1 || OPT_LS_FAIL_NEXT_STAGE==1) && OPT_BOUNDS!=1)
        err(" Exact visco PSV FWI: OPT_ALPHA_ADAPT = 1 and OPT_LS_FAIL_NEXT_STAGE = 1 require OPT_BOUNDS = 1. ");
    if(OPT_ALPHA_ADAPT==1 &&
       (!isfinite(OPT_ALPHA_ADAPT_FACTOR) || OPT_ALPHA_ADAPT_FACTOR<1.0f))
        err(" Exact visco PSV FWI: OPT_ALPHA_ADAPT_FACTOR must be finite and >= 1. ");
    if(OPT_ALPHA_ADAPT==1 && (!isfinite(EPS_SCALE) || !(EPS_SCALE>0.0f)))
        err(" Exact visco PSV FWI: OPT_ALPHA_ADAPT = 1 requires a finite EPS_SCALE > 0 (the upper limit of the initial step). ");
    /* Owner decision 2026-11-25 (review M2): only tested combinations. */
    if(OPT_PRECOND==2 && !P2_TAPER)
        err(" Exact visco PSV FWI: OPT_PRECOND = 2 requires SWS_TAPER_CIRCULAR_PER_SHOT = 1. ");
    if(OPT_LBFGS==1 && !((!P2_TAPER && OPT_PRECOND==0) ||
                         (P2_TAPER && OPT_PRECOND==2)))
        err(" Exact visco PSV FWI: OPT_LBFGS = 1 is qualified only with neither or both of SWS_TAPER_CIRCULAR_PER_SHOT = 1 and OPT_PRECOND = 2. ");
    if(!isfinite(OPT_PRECOND_EPS) || OPT_PRECOND_EPS<=0.0f || OPT_PRECOND_EPS>1.0f)
        err(" Exact visco PSV FWI: OPT_PRECOND_EPS must be finite, > 0 and <= 1. ");
    if(OPT_LBFGS_M<1 || OPT_LBFGS_M>20)
        err(" Exact visco PSV FWI: OPT_LBFGS_M must be in 1..20. ");
    if(P2_TAPER){
        if(SRTSHAPE!=3)
            err(" Exact visco PSV FWI: SWS_TAPER_CIRCULAR_PER_SHOT = 1 requires SRTSHAPE = 3 (sin^2) on the exact path; SRTSHAPE 1 and 2 are not implemented there. ");
        if(!isfinite(SRTRADIUS) || SRTRADIUS<DH)
            err(" Exact visco PSV FWI: SRTRADIUS must be finite and >= DH. ");
        if(FILTSIZE<0)
            err(" Exact visco PSV FWI: FILTSIZE must be >= 0. ");
    }
    if(visco_psv_exact_direction_enabled() &&
       (INV_VP_ITER>1 || INV_VS_ITER>1 || INV_RHO_ITER<=ITERMAX ||
        INV_QS_ITER<=ITERMAX))
        err(" Exact visco PSV FWI: OPT_STEP_SCALING = 2, 3 or 4 is qualified only for vp and vs active from the first iteration with rho and Q fixed (INV_VP_ITER, INV_VS_ITER <= 1; INV_RHO_ITER, INV_QS_ITER > ITERMAX). ");
    if(OPT_PRECOND==2 && READREC==2)
        err(" Exact visco PSV FWI: OPT_PRECOND = 2 requires one receiver file for all shots (READREC != 2). ");
}

/* Update mask M: 0.0f inside the FW CPML cells.  With a free surface
 * (PSV-P-3) the top FW rows are model cells, not CPML, and stay free. */
static float p2_mask(int j,int i){
    extern int FREE_SURF;
    int gi=i+POS[1]*NX, gj=j+POS[2]*NY;
    /* PSV-P-5: the fluid rows above the seafloor are fixed as well */
    /* P6-C1: cells above the surface and in the sponge of PSV_TOPO_C1 = 1 */
    return (gi<=FW || gi>NXG-FW || (!FREE_SURF && gj<=FW) || gj>NYG-FW ||
            psv_fluid_contact_fluid_row(gj) || psv_topo_c1_fixed_cell(j,i))?0.0f:1.0f;
}

static void p2_write_field(const char *kind,const char *class_name,
                           int stage,int iter,float **field){
    char filename[STRING_SIZE*2],local[STRING_SIZE*2];
    snprintf(filename,sizeof(filename),"%s_p2_stage_%d_it_%d.%s.%s",
             JACOBIAN,stage,iter,kind,class_name);
    writemod(filename,field,3);
    MPI_Barrier(SHOT_COMM);
    if(MYID_SHOT==0) mergemod(filename,3);
    MPI_Barrier(SHOT_COMM);
    snprintf(local,sizeof(local),"%s.%i.%i",filename,POS[1],POS[2]);
    remove(local);
}

/* ---- Per-gradient state: tapered sum G (3.1) and source energy E (3.3). */
static float **p2_tapered[P2_FIELDS];
static double *p2_energy=NULL;
static double *p2_shot_energy=NULL;   /* CPU: sum of the current shot */
static int p2_shot_pending=0;
static float **p2_precond=NULL;
static double *p2_receiver=NULL;
static int p2_receiver_count=-1;

static void p2_allocate(void){
    int k;
    if(P2_TAPER && !p2_tapered[0])
        for(k=0;k<P2_FIELDS;k++) p2_tapered[k]=matrix(1,NY,1,NX);
    if(OPT_PRECOND==2 && !p2_energy){
        p2_energy=calloc((size_t)NX*NY,sizeof(double));
        p2_shot_energy=calloc((size_t)NX*NY,sizeof(double));
        p2_receiver=calloc((size_t)NX*NY,sizeof(double));
        p2_precond=matrix(1,NY,1,NX);
        if(!p2_energy || !p2_shot_energy || !p2_receiver)
            err(" Exact visco PSV FWI: preconditioner allocation failed. ");
    }
}

/* Called once before the shot loop of every gradient evaluation. */
void visco_psv_exact_direction_begin_gradient(void){
    int i,j,k;
    if(!visco_psv_exact_direction_enabled()) return;
    p2_allocate();
    if(P2_TAPER)
        for(k=0;k<P2_FIELDS;k++)
            for(j=1;j<=NY;j++) for(i=1;i<=NX;i++) p2_tapered[k][j][i]=0.0f;
    if(OPT_PRECOND==2){
        memset(p2_energy,0,(size_t)NX*NY*sizeof(double));
        memset(p2_shot_energy,0,(size_t)NX*NY*sizeof(double));
        p2_shot_pending=0;
    }
}

/* CPU: add the finished shot sum to E and clear it.  E = sum over shots of
 * (sum over time steps of the shot), the same order as the CUDA backend,
 * which sums one shot on the device and adds it via energy_add (contract
 * 3.3, CPU and CUDA bitwise by construction). */
static void p2_energy_end_shot(void){
    size_t p,count=(size_t)NX*NY;
    if(!p2_shot_pending) return;
    for(p=0;p<count;p++){ p2_energy[p]+=p2_shot_energy[p]; p2_shot_energy[p]=0.0; }
    p2_shot_pending=0;
}

int visco_psv_exact_direction_energy_selected(void){
    return visco_psv_exact_direction_enabled() && OPT_PRECOND==2;
}

/* Source energy of the gradient forward run, one call per completed time
 * step.  Squares of binary32 values are exact in double, so the sum does not
 * depend on FMA contraction (contract 3.3). */
void visco_psv_exact_direction_energy_step(float **vx,float **vy){
    int i,j;
    if(!visco_psv_exact_direction_energy_selected() || !p2_shot_energy) return;
    for(j=1;j<=NY;j++) for(i=1;i<=NX;i++){
        double x=(double)vx[j][i],y=(double)vy[j][i];
        double t=x*x+y*y;
        p2_shot_energy[(size_t)(j-1)*NX+(i-1)]+=t;
    }
    p2_shot_pending=1;
}

/* The CUDA backend accumulates the same sum on the device and adds the
 * per-shot result here, row-major NX*NY. */
void visco_psv_exact_direction_energy_add(const double *energy){
    size_t p,count=(size_t)NX*NY;
    if(!visco_psv_exact_direction_energy_selected() || !p2_energy) return;
    if(p2_shot_pending)
        err(" Exact visco PSV FWI: CPU and CUDA source energy mixed in one gradient. ");
    for(p=0;p<count;p++) p2_energy[p]+=energy[p];
}

static double p2_taper_value(int gi,int gj,int is,int js){
    double dx=(double)(gi-is),dy=(double)(gj-js);
    double r=(double)DH*sqrt(dx*dx+dy*dy),R=(double)SRTRADIUS,s;
    if(r==0.0) return 0.0;
    /* FILTSIZE (legacy meaning): the cells within +-FILTSIZE of the source
     * are set to zero; FILTSIZE = 0 is the source cell, where T is 0 anyway. */
    if(abs(gi-is)<=FILTSIZE && abs(gj-js)<=FILTSIZE) return 0.0;
    if(r>=R) return 1.0;
    s=sin(PI*r/(2.0*R));
    return s*s;
}

/* Tapered FP32 shot sum (3.1).  data holds the per-shot physical gradient of
 * one class; cell (j,i) is data[offset+(j-1)*pitch+(i-1)].  The value added
 * to the raw sum is (float)data[...]; the same value is tapered here. */
void visco_psv_exact_direction_add_shot(const struct acq *acq,int shot,
        int field,const double *data,size_t pitch,size_t offset){
    int i,j,is,js;
    if(visco_psv_exact_direction_energy_selected()) p2_energy_end_shot();
    if(!visco_psv_exact_direction_enabled() || !P2_TAPER) return;
    if(field<0 || field>=P2_FIELDS || !p2_tapered[0])
        err(" Exact visco PSV FWI: tapered shot sum used before its allocation. ");
    is=iround(acq->srcpos[1][shot]/DH);
    js=iround(acq->srcpos[2][shot]/DH);
    for(j=1;j<=NY;j++) for(i=1;i<=NX;i++){
        float value=(float)data[offset+(size_t)(j-1)*pitch+(size_t)(i-1)];
        double taper=p2_taper_value(i+POS[1]*NX,j+POS[2]*NY,is,js);
        p2_tapered[field][j][i]+=(float)(taper*(double)value);
    }
}

/* 1 inside the taper zone Z of any shot, else 0. */
static int p2_in_taper_zone(const struct acq *acq,int nsrc,int gi,int gj){
    int s;
    if(!P2_TAPER) return 0;
    for(s=1;s<=nsrc;s++)
        if(p2_taper_value(gi,gj,iround(acq->srcpos[1][s]/DH),
                          iround(acq->srcpos[2][s]/DH))<1.0) return 1;
    return 0;
}

/* P of contract 3.3 from the accumulated energy and the receiver term. */
static void p2_build_precond(const struct acq *acq,int nsrc,int ntr_glob){
    int i,j,k,bad=0,any_bad=0;
    double local_max=0.0,w_max=0.0;
    if(ntr_glob<1) err(" Exact visco PSV FWI: OPT_PRECOND = 2 needs receivers. ");
    if(p2_receiver_count!=ntr_glob && OPT_PRECOND_REC_TERM==2){
        /* PSV-OPT-WERKZEUGE-01 W2: receiver-line term of SH-PRECOND-01 mode 2
         * (legacy EPRECOND = 3 structure) over the receiver columns */
        double x_min=(double)acq->recpos[1][1],x_max=(double)acq->recpos[1][1];
        for(k=2;k<=ntr_glob;k++){
            if((double)acq->recpos[1][k]<x_min) x_min=(double)acq->recpos[1][k];
            if((double)acq->recpos[1][k]>x_max) x_max=(double)acq->recpos[1][k];
        }
        if(!(x_min<x_max))
            err(" Exact visco PSV FWI: OPT_PRECOND_REC_TERM = 2 requires at least two distinct receiver columns. ");
        for(j=1;j<=NY;j++) for(i=1;i<=NX;i++)
            p2_receiver[(size_t)(j-1)*NX+(i-1)]=(double)visco_psv_exact_receiver_line_term(
                    i+POS[1]*NX,j+POS[2]*NY,x_min,x_max);
        p2_receiver_count=ntr_glob;
        if(MYID_SHOT==0)
            printf("Exact PSV receiver term: OPT_PRECOND_REC_TERM 2 (line) receivers %d x_min %.1f x_max %.1f\n",
                   ntr_glob,x_min,x_max);
    }
    if(p2_receiver_count!=ntr_glob){
        for(j=1;j<=NY;j++) for(i=1;i<=NX;i++){
            double sum=0.0;
            int gi=i+POS[1]*NX,gj=j+POS[2]*NY;
            for(k=1;k<=ntr_glob;k++){
                double dx=(double)(gi-acq->recpos[1][k]);
                double dy=(double)(gj-acq->recpos[2][k]);
                sum+=1.0/sqrt(dx*dx+dy*dy+1.0);
            }
            p2_receiver[(size_t)(j-1)*NX+(i-1)]=sum;
        }
        p2_receiver_count=ntr_glob;
    }
    for(j=1;j<=NY;j++) for(i=1;i<=NX;i++){
        size_t p=(size_t)(j-1)*NX+(i-1);
        double w;
        if(p2_mask(j,i)==0.0f) continue;
        w=sqrt(p2_energy[p])*p2_receiver[p];
        if(!isfinite(w) || w<0.0){ bad=1; continue; }
        if(!p2_in_taper_zone(acq,nsrc,i+POS[1]*NX,j+POS[2]*NY) && w>local_max)
            local_max=w;
    }
    MPI_Allreduce(&local_max,&w_max,1,MPI_DOUBLE,MPI_MAX,SHOT_COMM);
    MPI_Allreduce(&bad,&any_bad,1,MPI_INT,MPI_MAX,SHOT_COMM);
    if(any_bad || !(w_max>0.0) || !isfinite(w_max) ||
       !isfinite((float)(1.0/((double)OPT_PRECOND_EPS*w_max))))
        err(" Exact visco PSV FWI: illumination is zero or non-finite, or the preconditioner would overflow. ");
    for(j=1;j<=NY;j++) for(i=1;i<=NX;i++){
        size_t p=(size_t)(j-1)*NX+(i-1);
        p2_precond[j][i]=(p2_mask(j,i)!=0.0f)
            ? (float)(1.0/(sqrt(p2_energy[p])*p2_receiver[p]+
                           (double)OPT_PRECOND_EPS*w_max)) : 0.0f;
    }
}

/* PSV-OPT-WERKZEUGE-01 W1: depth weight below the top of the solid, the
 * first cell of each column with update mask 1 (below the fluid rows with
 * record 184, below the CPML without, row 1 with a free surface).  Built once
 * per run; collective over SHOT_COMM (column tops). */
static float **p2_topo=NULL;
static float **p2_metric=NULL;   /* W1 with L-BFGS: P * W, or W */

static void p2_build_topo(void){
    const int none=INT_MAX;
    int *top_local,*top,i,j,bad=0,any_bad=0;
    if(p2_topo) return;
    top_local=malloc((size_t)NXG*sizeof(int));
    top=malloc((size_t)NXG*sizeof(int));
    if(!top_local || !top) err(" Exact visco PSV FWI: depth-weight allocation failed. ");
    for(i=0;i<NXG;i++) top_local[i]=none;
    for(i=1;i<=NX;i++) for(j=1;j<=NY;j++)
        if(p2_mask(j,i)==1.0f){ top_local[POS[1]*NX+i-1]=POS[2]*NY+j; break; }
    MPI_Allreduce(top_local,top,NXG,MPI_INT,MPI_MIN,SHOT_COMM);
    p2_topo=matrix(1,NY,1,NX);
    for(j=1;j<=NY;j++) for(i=1;i<=NX;i++){
        int jtop=top[POS[1]*NX+i-1],depth;
        float w;
        if(jtop==none){ p2_topo[j][i]=1.0f; continue; }
        depth=POS[2]*NY+j-jtop;
        if(depth<0) depth=0;
        w=visco_psv_exact_topo_weight((double)DH*(double)depth,(double)TOPOTAPER_LENGTH,
                (double)RECTAPER_FLOOR,(double)TOPOTAPER_EXP,(double)TOPOTAPER_CLIP);
        if(!(w>0.0f) || !isfinite(w)) bad=1;
        p2_topo[j][i]=w;
    }
    MPI_Allreduce(&bad,&any_bad,1,MPI_INT,MPI_MAX,SHOT_COMM);
    free(top_local); free(top);
    if(any_bad) err(" Exact visco PSV FWI: depth weight (records 141-145) is not finite and > 0. ");
    if(MYID_SHOT==0)
        printf("Exact PSV depth weight: SWS_TAPER_GRAD_TOPO 1 TOPOTAPER_LENGTH %e RECTAPER_FLOOR %e TOPOTAPER_EXP %e TOPOTAPER_CLIP %e\n",
               (double)TOPOTAPER_LENGTH,(double)RECTAPER_FLOOR,(double)TOPOTAPER_EXP,
               (double)TOPOTAPER_CLIP);
}

/* P-2b.3: blocked cells of this iteration (vp, vs), 1.0f or 0.0f, and the
 * residence counters of the diagnostics (cells x 2 classes). */
static float **p2_blocked[2]={NULL,NULL};
static int *p2_residence=NULL;
static int p2_residence_stage=-1;
static int p2_restarts=0;

static float **p2_mask_field=NULL;

static void p2_build_mask_field(void){
    int i,j;
    if(p2_mask_field) return;
    p2_mask_field=matrix(1,NY,1,NX);
    for(j=1;j<=NY;j++) for(i=1;i<=NX;i++) p2_mask_field[j][i]=p2_mask(j,i);
}

/* Widths of the stage from its start model, each class with its own velocity. */
static void p2_smooth_begin_stage(float ***base,int stage){
    int c;
    p2_build_mask_field();
    for(c=0;c<2;c++){
        float **velocity=base[c?P2_VS:P2_VP];
        struct visco_sh_exact_spatfilter *f=&p2_smooth[c];
        if(visco_sh_exact_spatfilter_begin_stage(f,SPATFILTER,WD_DAMP,WD_DAMP1,FC_END,DH,
                1,velocity,velocity,p2_mask_field,NX,NY,POS[1],POS[2],NXG,NYG)!=0)
            err(" P6-C1 smoothing: the stage start failed. ");
        if(MYID_SHOT==0)
            printf("P6-C1 smoothing: stage %d SPATFILTER %d %s: reference frequency %g Hz, mean velocity %.9e m/s, sigma_x %.9e to %.9e cells, sigma_z %.9e to %.9e cells\n",
                   stage,SPATFILTER,p2_name[c?P2_VS:P2_VP],(double)FC_END,f->cbar,
                   f->sx_min,f->sx_max,f->sz_min,f->sz_max);
    }
    p2_smooth_stage=stage;
}

static int p2_smooth_apply(void *context,int c,double *field){
    return visco_sh_exact_spatfilter_apply((struct visco_sh_exact_spatfilter *)context+c,field);
}

/* out = Z D^(1/2) S D^(1/2) Z (scale q) / scale, D the depth weight W1 or 1,
 * scale the variable of the direction, Z without the blocked cells; the
 * factor scale^2 follows in the caller. */
static void p2_smooth_field(int c,float **q,float **scale,float **blocked,float **out){
    double *t=malloc((size_t)NX*NY*sizeof(double));
    int i,j;
    if(!t) err(" P6-C1 smoothing: allocation failed. ");
    for(j=1;j<=NY;j++) for(i=1;i<=NX;i++){
        int cell_free=p2_mask_field[j][i]!=0.0f && !(blocked && blocked[j][i]!=0.0f);
        t[(size_t)(j-1)*NX+(i-1)]=cell_free?sqrt(P2_W1?(double)p2_topo[j][i]:1.0)*
            (scale?(double)scale[j][i]:1.0)*(double)q[j][i]:0.0;
    }
    if(p2_smooth_apply(p2_smooth,c,t)!=0) err(" P6-C1 smoothing: the operator failed. ");
    for(j=1;j<=NY;j++) for(i=1;i<=NX;i++){
        int cell_free=p2_mask_field[j][i]!=0.0f && !(blocked && blocked[j][i]!=0.0f);
        out[j][i]=cell_free?(float)(sqrt(P2_W1?(double)p2_topo[j][i]:1.0)*
            t[(size_t)(j-1)*NX+(i-1)]/(scale?(double)scale[j][i]:1.0)):0.0f;
    }
    free(t);
}

/* L-BFGS of contract 3.4 on the fallback direction already in direction[]. */
static int p2_lbfgs_stage=-1;

static void p2_lbfgs(float ***gradient,float ***base,float ***direction,
        const struct visco_psv_exact_fwi_request *request,
        struct visco_psv_exact_direction_report *report){
    static const char *action_name[4]={"sd_empty","","sd_fallback","lbfgs"};
    static const char *pair_name[3]={"none","stored","skipped"};
    struct visco_psv_exact_lbfgs_request step;
    struct visco_psv_exact_lbfgs_report result;
    float **stage_base[VISCO_PSV_EXACT_LBFGS_CLASSES];
    int i,j,c,status;
    p2_build_mask_field();
    stage_base[0]=base[P2_VP]; stage_base[1]=base[P2_VS];
    if(request->iter==1 || request->stage!=p2_lbfgs_stage){
        status=visco_psv_exact_lbfgs_begin_stage_scaled(SHOT_COMM,NX,NY,
                OPT_LBFGS_M,stage_base,p2_mask_field,P2_SCALED);
        if(status!=0) err(" Exact visco PSV FWI: L-BFGS stage start failed. ");
        p2_lbfgs_stage=request->stage;
        p2_restarts=0;
    }
    memset(&step,0,sizeof(step));
    step.comm=SHOT_COMM; step.nx=NX; step.ny=NY;
    step.mask=p2_mask_field;
    step.precond=(OPT_PRECOND==2)?p2_precond:NULL;
    if(P2_W1){   /* PSV-OPT-WERKZEUGE-01 W1: H0 = gamma * P * W */
        if(!p2_metric) p2_metric=matrix(1,NY,1,NX);
        for(j=1;j<=NY;j++) for(i=1;i<=NX;i++)
            p2_metric[j][i]=(OPT_PRECOND==2)
                ? (float)((double)p2_precond[j][i]*(double)p2_topo[j][i])
                : p2_topo[j][i];
        step.precond=p2_metric;
    }
    step.per_class_kappa=(OPT_STEP_SCALING==4);   /* W4 */
    if(P2_SMOOTH){ step.metric_apply=p2_smooth_apply; step.metric_context=p2_smooth; }
    for(c=0;c<VISCO_PSV_EXACT_LBFGS_CLASSES;c++){
        int k=(c==0)?P2_VP:P2_VS;
        step.base[c]=base[k];
        step.gradient[c]=(P2_TAPER)?p2_tapered[k]:gradient[k];
        step.raw[c]=gradient[k];
        step.model_max[c]=report->model_max[k];
        step.step[c]=direction[k];
        step.blocked[c]=(OPT_BOUNDS==1)?p2_blocked[c]:NULL;
    }
    step.raw_pairs=(OPT_BOUNDS==1);   /* D2: pairs from the raw gradient */
    status=visco_psv_exact_lbfgs_step(&step,&result);
    if(status!=0) err(" Exact visco PSV FWI: L-BFGS direction failed. ");
    /* D2 (ii): the memory is cleared only by the descent-guard fallback */
    if(result.action==VISCO_PSV_EXACT_LBFGS_SD_FALLBACK) p2_restarts++;
    report->lbfgs_restarts=p2_restarts;
    report->lbfgs_blocked_entries=result.blocked_entries;
    report->lbfgs=1;
    report->lbfgs_action=result.action;
    report->lbfgs_pair=result.pair;
    report->lbfgs_pairs_used=result.pairs_used;
    report->lbfgs_curvature=result.curvature;
    report->lbfgs_gamma=result.gamma;
    report->lbfgs_descent=result.descent;
    report->lbfgs_raw_descent=result.raw_descent;
    report->lbfgs_kappa=result.kappa;
    report->lbfgs_kappa_class[0]=result.kappa_class[0];
    report->lbfgs_kappa_class[1]=result.kappa_class[1];
    if(MYID_SHOT==0 && OPT_STEP_SCALING==4 &&
       result.action==VISCO_PSV_EXACT_LBFGS_DIRECTION)
        printf("Exact PSV L-BFGS per-class scaling: stage %d iteration %d kappa vp %.9e vs %.9e\n",
               request->stage,request->iter,result.kappa_class[0],result.kappa_class[1]);
    if(MYID_SHOT==0)
        printf("Exact PSV L-BFGS: stage %d iteration %d action %s pair %s pairs %d curvature %.9e gamma %.9e descent %.9e raw %.9e kappa %.9e sigma %.9e %.9e\n",
               request->stage,request->iter,action_name[result.action],
               pair_name[result.pair],result.pairs_used,result.curvature,
               result.gamma,result.descent,result.raw_descent,result.kappa,
               result.sigma[0],result.sigma[1]);
    if(MYID_SHOT==0 && OPT_BOUNDS==1)
        printf("Exact PSV L-BFGS bounds: stage %d iteration %d blocked entries %ld restarts %d\n",
               request->stage,request->iter,result.blocked_entries,p2_restarts);
}

/* P-2b.3 / D3: blocked cells of this iteration from the base model and the
 * raw gradient, and the bound diagnostics. */
static void p2_bounds_scan(float ***gradient,float ***base,
        const struct visco_psv_exact_fwi_request *request,
        struct visco_psv_exact_direction_report *report){
    static const float *low[2]={&VPLOWERLIM,&VSLOWERLIM};
    static const float *high[2]={&VPUPPERLIM,&VSUPPERLIM};
    long local[8],global[8],first[4],first_global[4];
    int local_res[2]={0,0},c,i,j;
    if(!p2_residence){
        p2_residence=calloc((size_t)2*(size_t)NX*(size_t)NY,sizeof(int));
        if(!p2_residence) err(" Exact visco PSV FWI: bound diagnostics allocation failed. ");
    }
    if(request->iter==1 || request->stage!=p2_residence_stage){
        memset(p2_residence,0,(size_t)2*(size_t)NX*(size_t)NY*sizeof(int));
        p2_residence_stage=request->stage;
    }
    for(c=0;c<8;c++) local[c]=0;
    for(c=0;c<4;c++) first[c]=LONG_MAX;
    for(c=0;c<2;c++){
        int k=c?P2_VS:P2_VP;
        if(!p2_blocked[c]) p2_blocked[c]=matrix(1,NY,1,NX);
        for(j=1;j<=NY;j++) for(i=1;i<=NX;i++){
            float m=base[k][j][i];
            int *res=&p2_residence[(size_t)c*NX*NY+(size_t)(j-1)*NX+(i-1)];
            int side,blocked;
            long index;
            p2_blocked[c][j][i]=0.0f;
            if(p2_mask(j,i)==0.0f){ *res=0; continue; }
            side=(m<=*low[c])?0:((m>=*high[c])?1:-1);
            if(side<0){ *res=0; continue; }
            (*res)++;
            if(*res>local_res[c]) local_res[c]=*res;
            local[c*4+side]++;
            blocked=visco_psv_exact_bounds_blocked(m,*low[c],*high[c],gradient[k][j][i]);
            if(!blocked) continue;
            p2_blocked[c][j][i]=1.0f;
            local[c*4+2+side]++;
            index=(long)(j+POS[2]*NY-1)*(long)NXG+(long)(i+POS[1]*NX-1);
            if(index<first[c*2+side]) first[c*2+side]=index;
        }
    }
    MPI_Allreduce(local,global,8,MPI_LONG,MPI_SUM,SHOT_COMM);
    MPI_Allreduce(first,first_global,4,MPI_LONG,MPI_MIN,SHOT_COMM);
    MPI_Allreduce(local_res,report->max_residence,2,MPI_INT,MPI_MAX,SHOT_COMM);
    report->diagnostics=(OPT_DIAG_OUT==1);
    for(c=0;c<2;c++){
        int side;
        for(side=0;side<2;side++){
            report->at_bound[c][side]=global[c*4+side];
            report->blocked[c][side]=global[c*4+2+side];
            report->first_blocked[c][side]=
                first_global[c*2+side]==LONG_MAX?-1:first_global[c*2+side];
        }
    }
    if(MYID_SHOT==0 && OPT_DIAG_OUT==1)
        printf("Exact PSV bounds: stage %d iteration %d at bound vp %ld/%ld vs %ld/%ld blocked vp %ld/%ld vs %ld/%ld residence vp %d vs %d\n",
               request->stage,request->iter,
               report->at_bound[0][0],report->at_bound[0][1],
               report->at_bound[1][0],report->at_bound[1][1],
               report->blocked[0][0],report->blocked[0][1],
               report->blocked[1][0],report->blocked[1][1],
               report->max_residence[0],report->max_residence[1]);
}

static int p2_near(int gi,int gj,double x,double y){
    double dx=(double)DH*(double)gi-x,dy=(double)DH*(double)gj-y;
    return SRTRADIUS>0.0f && sqrt(dx*dx+dy*dy)<(double)SRTRADIUS;
}

void visco_psv_exact_direction_update_share(float ***base,
        const struct matPSV *material,
        const struct visco_psv_exact_fwi_request *request,double share[3]){
    const struct acq *acq=request->acquisition;
    double local[3]={0.0,0.0,0.0},global[3];
    int i,j,s;
    for(j=1;j<=NY;j++) for(i=1;i<=NX;i++){
        int gi=i+POS[1]*NX,gj=j+POS[2]*NY,source=0,receiver=0;
        double dvp=(double)material->ppi[j][i]-(double)base[P2_VP][j][i];
        double dvs=(double)material->pu[j][i]-(double)base[P2_VS][j][i];
        double e=dvp*dvp+dvs*dvs;
        if(e==0.0) continue;
        local[0]+=e;
        for(s=1;s<=request->nsrc && !source;s++)
            source=p2_near(gi,gj,(double)acq->srcpos[1][s],(double)acq->srcpos[2][s]);
        for(s=1;s<=request->ntr_glob && !receiver;s++)
            receiver=p2_near(gi,gj,(double)DH*(double)acq->recpos[1][s],
                             (double)DH*(double)acq->recpos[2][s]);
        if(source) local[1]+=e;
        if(receiver) local[2]+=e;
    }
    MPI_Allreduce(local,global,3,MPI_DOUBLE,MPI_SUM,SHOT_COMM);
    share[0]=global[0];
    share[1]=global[0]>0.0?global[1]/global[0]:0.0;
    share[2]=global[0]>0.0?global[2]/global[0]:0.0;
}

/* OPT_STEP_SCALING = 3: model m_s at the start of the stage (vp, vs). */
static float **p2_stage_model[2]={NULL,NULL};
static int p2_stage_model_stage=-1;

/* PSV-P-2c (docs/psv_p2c.md 3): a stop of the direction builder.  Returns 1
 * if the stage ends and the run goes on (record 137 = 1); the caller then
 * leaves the builder and the line search does not start.  Otherwise the
 * state is named (P-2c active only) and the run aborts with the P-2b
 * message. */
static int p2c_direction_stop(const struct visco_psv_exact_fwi_request *request,
        struct visco_psv_exact_direction_report *report,int state,int subcase,
        const char *message){
    char text[STRING_SIZE*2];
    if(visco_psv_exact_stage_continues(state,OPT_LS_FAIL_NEXT_STAGE)){
        report->stop_state=state;
        report->stop_subcase=subcase;
        return 1;
    }
    visco_psv_exact_stage_end_line(request->stage,request->iter,state,subcase);
    snprintf(text,sizeof(text),"%s",message);
    err(text);
    return 0;
}

/* Masked global maximum of |field| (contract 3.2). */
static double p2_masked_max(float **field){
    int i,j,bad=0,any_bad=0;
    double local=0.0,global=0.0;
    for(j=1;j<=NY;j++) for(i=1;i<=NX;i++)
        if(p2_mask(j,i)!=0.0f){
            double value=fabs((double)field[j][i]);
            if(!isfinite(value)) bad=1;
            else if(value>local) local=value;
        }
    MPI_Allreduce(&local,&global,1,MPI_DOUBLE,MPI_MAX,SHOT_COMM);
    MPI_Allreduce(&bad,&any_bad,1,MPI_INT,MPI_MAX,SHOT_COMM);
    return any_bad?(double)NAN:global;   /* non-finite input fails closed */
}

void visco_psv_exact_direction_build(float ***gradient,float ***base,
        const int *active,float ***direction,
        const struct visco_psv_exact_fwi_request *request,
        struct visco_psv_exact_direction_report *report){
    double local_gp=0.0,local_ratio=0.0,local_class[2]={0.0,0.0};
    int i,j,k,stage=request->stage,iter=request->iter;
    float **work=NULL;

    if(!visco_psv_exact_direction_enabled() || !report)
        err(" Exact visco PSV direction builder called outside its configuration. ");
    if(!active[P2_VP] || !active[P2_VS] || active[P2_RHO] ||
       active[P2_QP] || active[P2_QS])
        err(" Exact visco PSV FWI: OPT_STEP_SCALING = 2, 3 or 4 requires exactly vp and vs active. ");
    memset(report,0,sizeof(*report));
    if(P2_TAPER && !p2_tapered[0])
        err(" Exact visco PSV FWI: tapered shot sum is missing. ");
    if(P2_SCALED && (iter==1 || stage!=p2_stage_model_stage)){
        for(k=0;k<2;k++){
            if(!p2_stage_model[k]) p2_stage_model[k]=matrix(1,NY,1,NX);
            for(j=1;j<=NY;j++) for(i=1;i<=NX;i++)
                p2_stage_model[k][j][i]=base[k?P2_VS:P2_VP][j][i];
        }
        p2_stage_model_stage=stage;
    }
    if(OPT_BOUNDS==1) p2_bounds_scan(gradient,base,request,report);
    if(OPT_PRECOND==2){
        if(!p2_energy) err(" Exact visco PSV FWI: source energy is missing. ");
        p2_energy_end_shot();
        p2_build_precond(request->acquisition,request->nsrc,request->ntr_glob);
    }
    if(P2_W1) p2_build_topo();
    if(P2_SMOOTH && (iter==1 || stage!=p2_smooth_stage)) p2_smooth_begin_stage(base,stage);
    if(OPT_PRECOND==2 || OPT_BOUNDS==1 || P2_W1 || P2_SMOOTH) work=matrix(1,NY,1,NX);
    for(k=0;k<P2_FIELDS;k++){
        float **q=(P2_TAPER)?p2_tapered[k]:gradient[k];
        if(active[k] && OPT_PRECOND==2){
            for(j=1;j<=NY;j++) for(i=1;i<=NX;i++)
                work[j][i]=(float)((double)p2_precond[j][i]*(double)q[j][i]);
            q=work;
        }
        if(active[k] && P2_SMOOTH){
            /* P6-C1-GLAETTUNG-01: depth weight, S and bounds together */
            int c=(k==P2_VS)?1:0;
            p2_smooth_field(c,q,P2_SCALED?p2_stage_model[c]:NULL,
                            OPT_BOUNDS==1?p2_blocked[c]:NULL,work);
            q=work;
        } else
        if(active[k] && P2_W1){
            /* PSV-OPT-WERKZEUGE-01 W1: diagonal depth weight of the metric */
            for(j=1;j<=NY;j++) for(i=1;i<=NX;i++)
                work[j][i]=(float)((double)p2_topo[j][i]*(double)q[j][i]);
            q=work;
        }
        if(active[k] && OPT_BOUNDS==1 && !P2_SMOOTH){
            /* P-2b.3: blocked cells are removed from the direction (D2) */
            float **blocked=p2_blocked[k==P2_VS?1:0];
            for(j=1;j<=NY;j++) for(i=1;i<=NX;i++)
                work[j][i]=(blocked[j][i]!=0.0f)?0.0f:q[j][i];
            q=work;
        }
        if(!active[k]){
            for(j=1;j<=NY;j++) for(i=1;i<=NX;i++) direction[k][j][i]=0.0f;
            continue;
        }
        report->field_max[k]=p2_masked_max(q);
        report->model_max[k]=p2_masked_max(base[k]);
        if(OPT_BOUNDS==1 && report->field_max[k]==0.0 &&
           report->blocked[k==P2_VS?1:0][0]+report->blocked[k==P2_VS?1:0][1]>0){
            /* every non-zero cell of the class is blocked: no step in it */
            for(j=1;j<=NY;j++) for(i=1;i<=NX;i++) direction[k][j][i]=0.0f;
            continue;
        }
        if(!(report->field_max[k]>0.0) || !isfinite(report->field_max[k]) ||
           !(report->model_max[k]>0.0) || !isfinite(report->model_max[k]))
            p2c_direction_stop(request,report,VISCO_PSV_EXACT_STAGE_NUMERICAL_ERROR,
                VISCO_PSV_EXACT_STOP_NONFINITE,
                " Exact visco PSV FWI: masked search-direction or model maximum is zero or non-finite. ");
        if(P2_SCALED){
            /* parameter scaling x = m/m_s: u = M m_s^2 q, scaled jointly below
             * (W4, OPT_STEP_SCALING = 4: per class) */
            float **ms=p2_stage_model[k==P2_VS?1:0];
            for(j=1;j<=NY;j++) for(i=1;i<=NX;i++){
                double u=0.0;
                if(p2_mask(j,i)!=0.0f){
                    u=(double)ms[j][i]*(double)ms[j][i]*(double)q[j][i];
                    if(fabs(u)/report->model_max[k]>local_ratio)
                        local_ratio=fabs(u)/report->model_max[k];
                    if(fabs(u)/report->model_max[k]>local_class[k==P2_VS?1:0])
                        local_class[k==P2_VS?1:0]=fabs(u)/report->model_max[k];
                }
                direction[k][j][i]=(float)u;
            }
            continue;
        }
        for(j=1;j<=NY;j++) for(i=1;i<=NX;i++)
            direction[k][j][i]=(p2_mask(j,i)!=0.0f)
                ? (float)((double)q[j][i]*report->model_max[k]/
                          report->field_max[k]) : 0.0f;
    }
    if(P2_SCALED){
        /* step limitation: one common factor, max_c max|u_c|/modelmax_c = 1
         * (the kappa rule of L-BFGS); not a cell-wise relative bound */
        double ratio=0.0;
        MPI_Allreduce(&local_ratio,&ratio,1,MPI_DOUBLE,MPI_MAX,SHOT_COMM);
        if(OPT_BOUNDS==1 && ratio==0.0 &&
           p2c_direction_stop(request,report,VISCO_PSV_EXACT_STAGE_STATIONARY,
               VISCO_PSV_EXACT_STOP_ALL_BLOCKED,
               " Exact visco PSV FWI: stationary under the bounds (every cell with a non-zero direction is blocked). ")){
            if(work) free_matrix(work,1,NY,1,NX);
            return;
        }
        if(!(ratio>0.0) || !isfinite(ratio))
            p2c_direction_stop(request,report,VISCO_PSV_EXACT_STAGE_NUMERICAL_ERROR,
                VISCO_PSV_EXACT_STOP_NONFINITE,
                " Exact visco PSV FWI: joint search direction is zero or non-finite. ");
        if(OPT_STEP_SCALING==4){
            /* PSV-OPT-WERKZEUGE-01 W4: max|u_c|/modelmax_c = 1 per class; a
             * class whose field is zero everywhere keeps its zero direction */
            double class_ratio[2];
            MPI_Allreduce(local_class,class_ratio,2,MPI_DOUBLE,MPI_MAX,SHOT_COMM);
            report->class_ratio[0]=class_ratio[0];
            report->class_ratio[1]=class_ratio[1];
            for(k=0;k<P2_FIELDS;k++) if(active[k] && class_ratio[k==P2_VS?1:0]>0.0)
                for(j=1;j<=NY;j++) for(i=1;i<=NX;i++)
                    direction[k][j][i]=(float)((double)direction[k][j][i]/
                                               class_ratio[k==P2_VS?1:0]);
            if(MYID_SHOT==0 && OPT_DIAG_OUT==1)
                printf("Exact PSV per-class scaling: stage %d iteration %d ratio vp %.9e vs %.9e\n",
                       stage,iter,class_ratio[0],class_ratio[1]);
        } else
        for(k=0;k<P2_FIELDS;k++) if(active[k])
            for(j=1;j<=NY;j++) for(i=1;i<=NX;i++)
                direction[k][j][i]=(float)((double)direction[k][j][i]/ratio);
    }
    if(OPT_LBFGS==1) p2_lbfgs(gradient,base,direction,request,report);
    for(k=0;k<P2_FIELDS;k++) if(active[k])
        for(j=1;j<=NY;j++) for(i=1;i<=NX;i++)
            local_gp+=(double)gradient[k][j][i]*(double)direction[k][j][i];
    MPI_Allreduce(&local_gp,&report->gp,1,MPI_DOUBLE,MPI_SUM,SHOT_COMM);
    if(OPT_DIAG_OUT==1){
        for(k=0;k<P2_FIELDS;k++) if(active[k]){
            p2_write_field("grad",p2_name[k],stage,iter,gradient[k]);
            if(P2_TAPER)
                p2_write_field("tapered",p2_name[k],stage,iter,p2_tapered[k]);
            p2_write_field("step",p2_name[k],stage,iter,direction[k]);
        }
        if(OPT_PRECOND==2){
            for(j=1;j<=NY;j++) for(i=1;i<=NX;i++)
                work[j][i]=(float)p2_energy[(size_t)(j-1)*NX+(i-1)];
            p2_write_field("energy","all",stage,iter,work);
            p2_write_field("precond","all",stage,iter,p2_precond);
        }
        if(P2_W1) p2_write_field("topo","all",stage,iter,p2_topo);
    }
    if(work) free_matrix(work,1,NY,1,NX);
    if(OPT_BOUNDS==1 && report->gp==0.0){
        p2c_direction_stop(request,report,VISCO_PSV_EXACT_STAGE_STATIONARY,
            VISCO_PSV_EXACT_STOP_ALL_BLOCKED,
            " Exact visco PSV FWI: stationary under the bounds (every cell with a non-zero direction is blocked). ");
        return;
    }
    if(!(report->gp>0.0) || !isfinite(report->gp))
        p2c_direction_stop(request,report,
            isnan(report->gp)?VISCO_PSV_EXACT_STAGE_NUMERICAL_ERROR:
                              VISCO_PSV_EXACT_STAGE_LINESEARCH_FAILED,
            isnan(report->gp)?VISCO_PSV_EXACT_STOP_NONFINITE:
                              VISCO_PSV_EXACT_STOP_NO_DESCENT,
            " Exact visco PSV FWI: search direction is not a descent direction for the raw gradient (g.p <= 0). ");
}
