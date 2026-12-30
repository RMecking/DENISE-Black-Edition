/* PSV-P-2 L-BFGS unit harness: drives src/PSV/visco_psv_exact_lbfgs.c with
 * synthetic global fields, decomposed into nprocx slabs along x.
 *
 * Case file (native endian):
 *   int magic, nxg, nyg, memory, ncalls
 *   float mask[nyg*nxg]                       (row-major [j][i])
 *   per call: int flags (1: begin_stage first, 2: no step, 4: precond given,
 *                        8: begin_stage with memory 0,
 *                        16: begin_stage with local scaling, P-2b,
 *                        32: blocked fields given, 64: raw pairs, P-2b.3,
 *                        128: dense S given, one rank, P6-C1-GLAETTUNG-01)
 *             double model_max[2]
 *             float base[2], gradient[2], raw[2], step_in[2] (, precond)
 *             (, blocked[2]) (, double S[2][nyg*nxg][nyg*nxg])
 * Output file <prefix>.<rank>:
 *   per call: int begin_status (or 999), int step_status (or 999),
 *             int action, pair, pairs_used; double curvature, gamma, descent,
 *             raw_descent, kappa, sigma[2]; long blocked_entries;
 *             float step[2][ny*nx] (local slab)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include "visco_psv_exact_lbfgs.h"

#define MAGIC 0x50324c42

static void fail(const char *message){
    fprintf(stderr,"psv_p2_lbfgs_harness: %s\n",message);
    MPI_Abort(MPI_COMM_WORLD,2);
}

static float **grid(int ny,int nx){
    float **rows=malloc((size_t)(ny+1)*sizeof(float *));
    float *data=calloc((size_t)(ny+1)*(size_t)(nx+1),sizeof(float));
    int j;
    if(!rows || !data) fail("allocation failed");
    for(j=0;j<=ny;j++) rows[j]=data+(size_t)j*(size_t)(nx+1);
    return rows;
}

static void read_slab(FILE *in,float **local,int nxg,int nyg,int nx,int offset){
    float *row=malloc((size_t)nxg*sizeof(float));
    int i,j;
    if(!row) fail("allocation failed");
    for(j=1;j<=nyg;j++){
        if(fread(row,sizeof(float),(size_t)nxg,in)!=(size_t)nxg) fail("short case file");
        for(i=1;i<=nx;i++) local[j][i]=row[offset+i-1];
    }
    free(row);
}

/* field = S_c field with a dense S_c, the metric_apply of the request */
struct dense { size_t n; double *s,*work; };
static int apply_dense(void *context,int c,double *field){
    struct dense *d=context; size_t a,b;
    for(a=0;a<d->n;a++){
        const double *row=d->s+((size_t)c*d->n+a)*d->n;
        d->work[a]=0.0;
        for(b=0;b<d->n;b++) d->work[a]+=row[b]*field[b];
    }
    memcpy(field,d->work,d->n*sizeof(double));
    return 0;
}

int main(int argc,char **argv){
    int rank,size,header[5],nxg,nyg,memory,ncalls,nx,offset,call,c,i,j;
    float **mask,**base[2],**gradient[2],**raw[2],**step[2],**precond,**blocked[2];
    char name[4096];
    struct dense dense={0,NULL,NULL};
    FILE *in,*out;
    MPI_Init(&argc,&argv);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    if(argc!=3) fail("usage: harness CASE OUTPUT_PREFIX");
    in=fopen(argv[1],"rb");
    if(!in || fread(header,sizeof(int),5,in)!=5 || header[0]!=MAGIC) fail("bad case file");
    nxg=header[1]; nyg=header[2]; memory=header[3]; ncalls=header[4];
    if(nxg%size) fail("nxg must be divisible by the rank count");
    nx=nxg/size; offset=rank*nx;
    mask=grid(nyg,nx); precond=grid(nyg,nx);
    for(c=0;c<2;c++){
        base[c]=grid(nyg,nx); gradient[c]=grid(nyg,nx);
        raw[c]=grid(nyg,nx); step[c]=grid(nyg,nx); blocked[c]=grid(nyg,nx);
    }
    read_slab(in,mask,nxg,nyg,nx,offset);
    snprintf(name,sizeof(name),"%s.%d",argv[2],rank);
    out=fopen(name,"wb");
    if(!out) fail("cannot open output");
    for(call=0;call<ncalls;call++){
        struct visco_psv_exact_lbfgs_request request;
        struct visco_psv_exact_lbfgs_report report;
        int flags,begin_status=999,step_status=999,ints[3];
        double model_max[2],doubles[7];
        if(fread(&flags,sizeof(int),1,in)!=1 ||
           fread(model_max,sizeof(double),2,in)!=2) fail("short case file");
        for(c=0;c<2;c++) read_slab(in,base[c],nxg,nyg,nx,offset);
        for(c=0;c<2;c++) read_slab(in,gradient[c],nxg,nyg,nx,offset);
        for(c=0;c<2;c++) read_slab(in,raw[c],nxg,nyg,nx,offset);
        for(c=0;c<2;c++) read_slab(in,step[c],nxg,nyg,nx,offset);
        if(flags&4) read_slab(in,precond,nxg,nyg,nx,offset);
        if(flags&32) for(c=0;c<2;c++) read_slab(in,blocked[c],nxg,nyg,nx,offset);
        if(flags&128){
            if(size!=1) fail("dense S needs one rank");
            dense.n=(size_t)nxg*(size_t)nyg;
            if(!dense.s) dense.s=malloc(2*dense.n*dense.n*sizeof(double));
            if(!dense.work) dense.work=malloc(dense.n*sizeof(double));
            if(!dense.s || !dense.work) fail("allocation failed");
            if(fread(dense.s,sizeof(double),2*dense.n*dense.n,in)!=2*dense.n*dense.n)
                fail("short case file");
        }
        if(flags&1)
            begin_status=(flags&16)
                ? visco_psv_exact_lbfgs_begin_stage_scaled(MPI_COMM_WORLD,nx,nyg,
                      (flags&8)?0:memory,base,mask,1)
                : visco_psv_exact_lbfgs_begin_stage(MPI_COMM_WORLD,nx,nyg,
                      (flags&8)?0:memory,base,mask);
        memset(&report,0,sizeof(report));
        if(!(flags&2)){
            memset(&request,0,sizeof(request));
            request.comm=MPI_COMM_WORLD; request.nx=nx; request.ny=nyg;
            request.mask=mask; request.precond=(flags&4)?precond:NULL;
            for(c=0;c<2;c++){
                request.base[c]=base[c]; request.gradient[c]=gradient[c];
                request.raw[c]=raw[c]; request.step[c]=step[c];
                request.model_max[c]=model_max[c];
                request.blocked[c]=(flags&32)?blocked[c]:NULL;
            }
            request.raw_pairs=(flags&64)?1:0;
            if(flags&128){ request.metric_apply=apply_dense; request.metric_context=&dense; }
            step_status=visco_psv_exact_lbfgs_step(&request,&report);
        }
        ints[0]=report.action; ints[1]=report.pair; ints[2]=report.pairs_used;
        doubles[0]=report.curvature; doubles[1]=report.gamma;
        doubles[2]=report.descent; doubles[3]=report.raw_descent;
        doubles[4]=report.kappa; doubles[5]=report.sigma[0];
        doubles[6]=report.sigma[1];
        fwrite(&begin_status,sizeof(int),1,out);
        fwrite(&step_status,sizeof(int),1,out);
        fwrite(ints,sizeof(int),3,out);
        fwrite(doubles,sizeof(double),7,out);
        fwrite(&report.blocked_entries,sizeof(long),1,out);
        for(c=0;c<2;c++) for(j=1;j<=nyg;j++) for(i=1;i<=nx;i++)
            fwrite(&step[c][j][i],sizeof(float),1,out);
    }
    fclose(out); fclose(in);
    visco_psv_exact_lbfgs_free();
    MPI_Finalize();
    return 0;
}
