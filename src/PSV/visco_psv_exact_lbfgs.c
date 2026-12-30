/* PSV-P-2: limited-memory BFGS direction for the exact visco-PSV FWI.
 * Contract: docs/psv_p2_search_direction.md, section 3.4 (algorithm of
 * docs/sh_lbfgs_01_contract.md 3.3 with the substitutions listed there).
 *
 * The unit is self-contained: it uses MPI and libm only, calls no err() and
 * touches no DENISE global.  Arrays are 1-based [j][i], own cells only.
 * All functions are collective over the communicator of the request. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include "visco_psv_exact_lbfgs.h"

#define CLASSES VISCO_PSV_EXACT_LBFGS_CLASSES

static struct {
    int nx, ny, memory, pairs, ready, has_previous;
    size_t cells, entries;
    float *s, *y;              /* memory x entries, oldest pair first */
    double rho[VISCO_PSV_EXACT_LBFGS_MAX_MEMORY];
    float *previous_model, *previous_gradient;
    double sigma[CLASSES];
    double *q, *r, *metric;
    double *scale;             /* variable scale per entry: sigma_c or m_s */
} lb;

static size_t entry(int c,int j,int i){
    return (size_t)c*lb.cells+(size_t)(j-1)*(size_t)lb.nx+(size_t)(i-1);
}

/* P-2b.3: entry (c,j,i) takes part in the direction (inside the mask and
 * not blocked by its bound in this iteration). */
static int free_entry(const struct visco_psv_exact_lbfgs_request *request,
                      int c,int j,int i){
    if(request->mask[j][i]==0.0f) return 0;
    return !(request->blocked[c] && request->blocked[c][j][i]!=0.0f);
}

/* Gradient of the curvature pairs: raw gradient of J with raw_pairs (P-2b.3,
 * D2), else the gradient G of the direction (P-2). */
static float pair_gradient(const struct visco_psv_exact_lbfgs_request *request,
                           int c,int j,int i){
    return request->raw_pairs?request->raw[c][j][i]:request->gradient[c][j][i];
}

static int collective_failure(MPI_Comm comm,int local){
    int global=0;
    if(MPI_Allreduce(&local,&global,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS) return 1;
    return global;
}

static int global_sum(MPI_Comm comm,double local,double *global){
    return MPI_Allreduce(&local,global,1,MPI_DOUBLE,MPI_SUM,comm)!=MPI_SUCCESS;
}

void visco_psv_exact_lbfgs_free(void){
    free(lb.s); free(lb.y); free(lb.previous_model); free(lb.previous_gradient);
    free(lb.q); free(lb.r); free(lb.metric); free(lb.scale);
    memset(&lb,0,sizeof(lb));
}

/* Freeze the class scales sigma_c (masked RMS of the base model) and clear
 * the memory.  Returns 0, or -41 invalid arguments, -42 allocation failure,
 * -44 invalid mask or base value, -45 empty mask or sigma not > 0,
 * -49 MPI failure.  The state is unusable after a non-zero return. */
int visco_psv_exact_lbfgs_begin_stage(MPI_Comm comm,int nx,int ny,int memory,
        float **base[CLASSES],float **mask){
    return visco_psv_exact_lbfgs_begin_stage_scaled(comm,nx,ny,memory,base,mask,0);
}

int visco_psv_exact_lbfgs_begin_stage_scaled(MPI_Comm comm,int nx,int ny,
        int memory,float **base[CLASSES],float **mask,int local_scale){
    double local[CLASSES+1],global[CLASSES+1];
    int c,i,j,bad=0;
    if(nx<1 || ny<1 || memory<1 || memory>VISCO_PSV_EXACT_LBFGS_MAX_MEMORY ||
       !base || !mask) bad=1;
    for(c=0;c<CLASSES && !bad;c++) if(!base[c]) bad=1;
    if(collective_failure(comm,bad)) return -41;
    if(lb.nx!=nx || lb.ny!=ny || lb.memory!=memory || !lb.s){
        visco_psv_exact_lbfgs_free();
        lb.nx=nx; lb.ny=ny; lb.memory=memory;
        lb.cells=(size_t)nx*(size_t)ny; lb.entries=CLASSES*lb.cells;
        lb.s=calloc((size_t)memory*lb.entries,sizeof(float));
        lb.y=calloc((size_t)memory*lb.entries,sizeof(float));
        lb.previous_model=calloc(lb.entries,sizeof(float));
        lb.previous_gradient=calloc(lb.entries,sizeof(float));
        lb.q=calloc(lb.entries,sizeof(double));
        lb.r=calloc(lb.entries,sizeof(double));
        lb.metric=calloc(lb.entries,sizeof(double));
        lb.scale=calloc(lb.entries,sizeof(double));
        bad=!lb.s || !lb.y || !lb.previous_model || !lb.previous_gradient ||
            !lb.q || !lb.r || !lb.metric || !lb.scale;
        if(collective_failure(comm,bad)){ visco_psv_exact_lbfgs_free(); return -42; }
    }
    lb.pairs=0; lb.has_previous=0; lb.ready=0;
    for(c=0;c<=CLASSES;c++) local[c]=0.0;
    for(j=1;j<=ny;j++) for(i=1;i<=nx;i++){
        if(mask[j][i]==0.0f) continue;
        if(mask[j][i]!=1.0f){ bad=1; continue; }
        local[CLASSES]+=1.0;
        for(c=0;c<CLASSES;c++){
            double value=(double)base[c][j][i];
            if(!isfinite(value) || value<=0.0) bad=1;
            else local[c]+=value*value;
        }
    }
    if(collective_failure(comm,bad)) return -44;
    if(MPI_Allreduce(local,global,CLASSES+1,MPI_DOUBLE,MPI_SUM,comm)!=MPI_SUCCESS)
        return -49;
    if(!(global[CLASSES]>0.0)) return -45;
    for(c=0;c<CLASSES;c++){
        lb.sigma[c]=sqrt(global[c]/global[CLASSES]);
        if(!isfinite(lb.sigma[c]) || !(lb.sigma[c]>0.0)) return -45;
    }
    for(c=0;c<CLASSES;c++) for(j=1;j<=ny;j++) for(i=1;i<=nx;i++)
        lb.scale[entry(c,j,i)]=(mask[j][i]==0.0f)?0.0:
            (local_scale?(double)base[c][j][i]:lb.sigma[c]);
    lb.ready=1;
    return 0;
}

/* Global sum over the entry set of a[e]*b[e]; the arrays hold zeros outside
 * the mask, so the plain sum over own cells is the masked sum. */
static int dot_ff(MPI_Comm comm,const float *a,const float *b,double *result){
    double local=0.0; size_t e;
    for(e=0;e<lb.entries;e++) local+=(double)a[e]*(double)b[e];
    return global_sum(comm,local,result);
}

static int dot_fd(MPI_Comm comm,const float *a,const double *b,double *result){
    double local=0.0; size_t e;
    for(e=0;e<lb.entries;e++) local+=(double)a[e]*b[e];
    return global_sum(comm,local,result);
}

/* P6-C1-GLAETTUNG-01: out = D^(1/2) S D^(1/2) in, class by class, D the metric
 * (0 outside the mask); in and out may not overlap.  Returns 0 or -48. */
static int apply_smoothed_metric(const struct visco_psv_exact_lbfgs_request *request,
                                 const double *in,double *out){
    size_t e; int c,bad=0;
    for(e=0;e<lb.entries;e++) out[e]=sqrt(lb.metric[e])*in[e];
    for(c=0;c<CLASSES;c++)
        if(request->metric_apply(request->metric_context,c,out+(size_t)c*lb.cells)) bad=1;
    if(collective_failure(request->comm,bad)) return -48;
    for(e=0;e<lb.entries;e++) out[e]*=sqrt(lb.metric[e]);
    return 0;
}

/* Replace the fallback direction in request->step by the L-BFGS direction
 * when a qualified one exists.  Returns 0, or -41 invalid arguments or state,
 * -44 invalid field values, -48 metric_apply failed, -49 MPI failure.  After
 * -41 or -44 the step arrays and the state are unchanged; -48 and -49 leave the
 * state undefined and the caller must abort. */
int visco_psv_exact_lbfgs_step(
        const struct visco_psv_exact_lbfgs_request *request,
        struct visco_psv_exact_lbfgs_report *report){
    struct visco_psv_exact_lbfgs_report out;
    MPI_Comm comm;
    double alpha[VISCO_PSV_EXACT_LBFGS_MAX_MEMORY];
    double ss=0.0,yy=0.0,sy=0.0,gd=0.0,gDg=0.0,dDd=0.0,raw=0.0;
    double local[3],global[3],local_ratio=0.0,ratio=0.0;
    float *s_new,*y_new;
    int c,i,j,k,bad=0,handled=0;
    size_t e;

    if(!request || !report) return -41;
    comm=request->comm;
    if(!lb.ready || request->nx!=lb.nx || request->ny!=lb.ny || !request->mask)
        bad=1;
    for(c=0;c<CLASSES && !bad;c++)
        if(!request->base[c] || !request->gradient[c] || !request->raw[c] ||
           !request->step[c] || !(request->model_max[c]>0.0) ||
           !isfinite(request->model_max[c])) bad=1;
    if(collective_failure(comm,bad)) return -41;
    for(j=1;j<=lb.ny;j++) for(i=1;i<=lb.nx;i++){
        float m=request->mask[j][i];
        if(m==0.0f) continue;
        if(m!=1.0f){ bad=1; continue; }
        for(c=0;c<CLASSES;c++)
            if(!isfinite(request->base[c][j][i]) || request->base[c][j][i]<=0.0f ||
               !isfinite(request->gradient[c][j][i]) ||
               !isfinite(request->raw[c][j][i])) bad=1;
        if(request->precond &&
           (!isfinite(request->precond[j][i]) || request->precond[j][i]<=0.0f))
            bad=1;
        for(c=0;c<CLASSES;c++)
            if(request->blocked[c] && request->blocked[c][j][i]!=0.0f &&
               request->blocked[c][j][i]!=1.0f) bad=1;
    }
    if(collective_failure(comm,bad)) return -44;

    memset(&out,0,sizeof(out));
    for(c=0;c<CLASSES;c++) out.sigma[c]=lb.sigma[c];

    /* Candidate pair in class-scaled variables, stored as binary32. */
    if(lb.has_previous){
        s_new=malloc(lb.entries*sizeof(float));
        y_new=malloc(lb.entries*sizeof(float));
        if(collective_failure(comm,!s_new || !y_new)){
            free(s_new); free(y_new); return -41;
        }
        memset(s_new,0,lb.entries*sizeof(float));
        memset(y_new,0,lb.entries*sizeof(float));
        for(c=0;c<CLASSES;c++) for(j=1;j<=lb.ny;j++) for(i=1;i<=lb.nx;i++){
            if(request->mask[j][i]==0.0f) continue;
            e=entry(c,j,i);
            s_new[e]=(float)(((double)request->base[c][j][i]-
                              (double)lb.previous_model[e])/lb.scale[e]);
            y_new[e]=(float)(lb.scale[e]*((double)pair_gradient(request,c,j,i)-
                                          (double)lb.previous_gradient[e]));
        }
        local[0]=local[1]=local[2]=0.0;
        for(e=0;e<lb.entries;e++){
            local[0]+=(double)s_new[e]*(double)s_new[e];
            local[1]+=(double)y_new[e]*(double)y_new[e];
            local[2]+=(double)s_new[e]*(double)y_new[e];
        }
        if(MPI_Allreduce(local,global,3,MPI_DOUBLE,MPI_SUM,comm)!=MPI_SUCCESS){
            free(s_new); free(y_new); return -49;
        }
        ss=global[0]; yy=global[1]; sy=global[2];
        if(ss>0.0 && yy>0.0 && isfinite(sy/sqrt(ss*yy)))
            out.curvature=sy/sqrt(ss*yy);
        if(ss>0.0 && yy>0.0 && isfinite(sy) && sy>1e-8*sqrt(ss*yy)){
            if(lb.pairs==lb.memory){
                memmove(lb.s,lb.s+lb.entries,(size_t)(lb.memory-1)*lb.entries*sizeof(float));
                memmove(lb.y,lb.y+lb.entries,(size_t)(lb.memory-1)*lb.entries*sizeof(float));
                memmove(lb.rho,lb.rho+1,(size_t)(lb.memory-1)*sizeof(double));
                lb.pairs--;
            }
            memcpy(lb.s+(size_t)lb.pairs*lb.entries,s_new,lb.entries*sizeof(float));
            memcpy(lb.y+(size_t)lb.pairs*lb.entries,y_new,lb.entries*sizeof(float));
            lb.rho[lb.pairs]=1.0/sy;
            lb.pairs++;
            out.pair=VISCO_PSV_EXACT_LBFGS_PAIR_STORED;
        } else out.pair=VISCO_PSV_EXACT_LBFGS_PAIR_SKIPPED;
        free(s_new); free(y_new);
    }

    if(lb.pairs==0){
        out.action=VISCO_PSV_EXACT_LBFGS_SD_EMPTY;
    } else {
        const float *s_last=lb.s+(size_t)(lb.pairs-1)*lb.entries;
        const float *y_last=lb.y+(size_t)(lb.pairs-1)*lb.entries;
        double denominator=0.0,local_d=0.0,s_y_last=0.0;
        /* q = g_x = sigma*G and metric D = P on the entry set, 0 elsewhere;
         * P-2b.3: q = 0 on blocked entries (projection Z before H) */
        for(c=0;c<CLASSES;c++) for(j=1;j<=lb.ny;j++) for(i=1;i<=lb.nx;i++){
            e=entry(c,j,i);
            if(request->mask[j][i]==0.0f){ lb.q[e]=0.0; lb.metric[e]=0.0; continue; }
            lb.q[e]=free_entry(request,c,j,i)?
                    lb.scale[e]*(double)request->gradient[c][j][i]:0.0;
            lb.metric[e]=request->precond?(double)request->precond[j][i]:1.0;
            if(!free_entry(request,c,j,i)) out.blocked_entries++;
        }
        for(k=lb.pairs-1;k>=0;k--){
            double product;
            if(dot_fd(comm,lb.s+(size_t)k*lb.entries,lb.q,&product)) return -49;
            alpha[k]=lb.rho[k]*product;
            for(e=0;e<lb.entries;e++)
                lb.q[e]-=alpha[k]*(double)lb.y[(size_t)k*lb.entries+e];
        }
        if(request->metric_apply){
            /* y . D^(1/2) S D^(1/2) y; blocked entries stay in, as below */
            double *y_field=malloc(lb.entries*sizeof(double));
            int status;
            if(collective_failure(comm,!y_field)){ free(y_field); return -48; }
            for(e=0;e<lb.entries;e++) y_field[e]=(double)y_last[e];
            status=apply_smoothed_metric(request,y_field,lb.r);
            free(y_field);
            if(status) return status;
            for(e=0;e<lb.entries;e++) local_d+=(double)y_last[e]*lb.r[e];
        } else
        for(e=0;e<lb.entries;e++)
            local_d+=lb.metric[e]*(double)y_last[e]*(double)y_last[e];
        if(global_sum(comm,local_d,&denominator)) return -49;
        if(dot_ff(comm,s_last,y_last,&s_y_last)) return -49;
        out.gamma=s_y_last/denominator;
        if(request->metric_apply){
            int status=apply_smoothed_metric(request,lb.q,lb.r);
            if(status) return status;
            for(e=0;e<lb.entries;e++) lb.r[e]*=out.gamma;
        } else
        for(e=0;e<lb.entries;e++) lb.r[e]=out.gamma*lb.metric[e]*lb.q[e];
        for(k=0;k<lb.pairs;k++){
            double product,beta;
            if(dot_fd(comm,lb.y+(size_t)k*lb.entries,lb.r,&product)) return -49;
            beta=lb.rho[k]*product;
            for(e=0;e<lb.entries;e++)
                lb.r[e]+=(alpha[k]-beta)*(double)lb.s[(size_t)k*lb.entries+e];
        }
        /* P-2b.3: r = 0 on blocked entries (projection Z after H) */
        for(c=0;c<CLASSES;c++) for(j=1;j<=lb.ny;j++) for(i=1;i<=lb.nx;i++)
            if(!free_entry(request,c,j,i)) lb.r[entry(c,j,i)]=0.0;
        {
            long local_blocked=out.blocked_entries;
            if(MPI_Allreduce(&local_blocked,&out.blocked_entries,1,MPI_LONG,
                             MPI_SUM,comm)!=MPI_SUCCESS) return -49;
        }
        /* descent tests: SH test on G, and the raw gradient of J */
        local[0]=local[1]=local[2]=0.0; local_d=0.0;
        for(c=0;c<CLASSES;c++) for(j=1;j<=lb.ny;j++) for(i=1;i<=lb.nx;i++){
            double gx;
            if(!free_entry(request,c,j,i)) continue;
            e=entry(c,j,i);
            gx=lb.scale[e]*(double)request->gradient[c][j][i];
            local[0]+=gx*lb.r[e];
            /* with S the inverse of H0 is not available: Euclidean test */
            local[1]+=(request->metric_apply?1.0:lb.metric[e])*gx*gx;
            local[2]+=lb.r[e]*lb.r[e]/(request->metric_apply?1.0:lb.metric[e]);
            local_d+=(double)request->raw[c][j][i]*lb.scale[e]*lb.r[e];
        }
        if(MPI_Allreduce(local,global,3,MPI_DOUBLE,MPI_SUM,comm)!=MPI_SUCCESS)
            return -49;
        if(global_sum(comm,local_d,&raw)) return -49;
        gd=global[0]; gDg=global[1]; dDd=global[2];
        out.pairs_used=lb.pairs;
        out.raw_descent=raw;
        if(gDg>0.0 && dDd>0.0 && isfinite(gd/sqrt(gDg*dDd)))
            out.descent=gd/sqrt(gDg*dDd);
        if(isfinite(gd) && gDg>0.0 && dDd>0.0 && gd>1e-8*sqrt(gDg*dDd) &&
           isfinite(raw) && raw>0.0 && request->per_class_kappa){
            /* PSV-OPT-WERKZEUGE-01 W4: max|step_c|/model_max_c = 1 per class;
             * a class without a non-zero entry keeps a zero step */
            double local_class[2*CLASSES],global_class[2*CLASSES];
            double ratio_class[CLASSES],scaled_raw=0.0;
            for(c=0;c<2*CLASSES;c++) local_class[c]=0.0;
            for(c=0;c<CLASSES;c++) for(j=1;j<=lb.ny;j++) for(i=1;i<=lb.nx;i++){
                double value;
                if(request->mask[j][i]==0.0f) continue;
                value=fabs(lb.scale[entry(c,j,i)]*lb.r[entry(c,j,i)])/request->model_max[c];
                if(value>local_class[c]) local_class[c]=value;
            }
            if(MPI_Allreduce(local_class,global_class,CLASSES,MPI_DOUBLE,MPI_MAX,comm)
               !=MPI_SUCCESS) return -49;
            /* raw descent per class, for the descent test of the per-class
             * scaled step: sum_c kappa_c * raw_c > 0 */
            for(c=0;c<CLASSES;c++) for(j=1;j<=lb.ny;j++) for(i=1;i<=lb.nx;i++){
                if(!free_entry(request,c,j,i)) continue;
                e=entry(c,j,i);
                local_class[CLASSES+c]+=(double)request->raw[c][j][i]*lb.scale[e]*lb.r[e];
            }
            if(MPI_Allreduce(local_class+CLASSES,global_class+CLASSES,CLASSES,
                             MPI_DOUBLE,MPI_SUM,comm)!=MPI_SUCCESS) return -49;
            for(c=0;c<CLASSES;c++){
                ratio_class[c]=global_class[c];
                if(!isfinite(ratio_class[c])){ ratio=NAN; break; }
                if(ratio_class[c]>ratio) ratio=ratio_class[c];
                if(ratio_class[c]>0.0)
                    scaled_raw+=global_class[CLASSES+c]/ratio_class[c];
            }
            if(ratio>0.0 && isfinite(ratio) && isfinite(scaled_raw) && scaled_raw>0.0){
                out.action=VISCO_PSV_EXACT_LBFGS_DIRECTION;
                out.kappa=1.0/ratio;
                for(c=0;c<CLASSES;c++)
                    out.kappa_class[c]=ratio_class[c]>0.0?1.0/ratio_class[c]:0.0;
                for(c=0;c<CLASSES;c++) for(j=1;j<=lb.ny;j++) for(i=1;i<=lb.nx;i++)
                    request->step[c][j][i]=(request->mask[j][i]==0.0f)?0.0f:
                        (float)(lb.scale[entry(c,j,i)]*out.kappa_class[c]*lb.r[entry(c,j,i)]);
            } else {
                out.action=VISCO_PSV_EXACT_LBFGS_SD_FALLBACK;
                lb.pairs=0;
            }
            handled=1;   /* the joint branch below is not taken */
        } else
        if(isfinite(gd) && gDg>0.0 && dDd>0.0 && gd>1e-8*sqrt(gDg*dDd) &&
           isfinite(raw) && raw>0.0){
            for(c=0;c<CLASSES;c++) for(j=1;j<=lb.ny;j++) for(i=1;i<=lb.nx;i++){
                double value;
                if(request->mask[j][i]==0.0f) continue;
                value=fabs(lb.scale[entry(c,j,i)]*lb.r[entry(c,j,i)])/request->model_max[c];
                if(value>local_ratio) local_ratio=value;
            }
            if(MPI_Allreduce(&local_ratio,&ratio,1,MPI_DOUBLE,MPI_MAX,comm)!=MPI_SUCCESS)
                return -49;
        }
        if(handled){
            /* W4 handled above */
        } else
        if(ratio>0.0 && isfinite(ratio)){
            out.action=VISCO_PSV_EXACT_LBFGS_DIRECTION;
            out.kappa=1.0/ratio;
            for(c=0;c<CLASSES;c++) for(j=1;j<=lb.ny;j++) for(i=1;i<=lb.nx;i++)
                request->step[c][j][i]=(request->mask[j][i]==0.0f)?0.0f:
                    (float)(lb.scale[entry(c,j,i)]*out.kappa*lb.r[entry(c,j,i)]);
        } else {
            out.action=VISCO_PSV_EXACT_LBFGS_SD_FALLBACK;
            lb.pairs=0;
        }
    }
    for(c=0;c<CLASSES;c++) for(j=1;j<=lb.ny;j++) for(i=1;i<=lb.nx;i++){
        e=entry(c,j,i);
        lb.previous_model[e]=request->base[c][j][i];
        lb.previous_gradient[e]=pair_gradient(request,c,j,i);
    }
    lb.has_previous=1;
    *report=out;
    return 0;
}
