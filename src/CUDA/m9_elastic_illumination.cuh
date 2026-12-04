/* A-1 read-only background walk and source-side illumination (Q1a).
 * Consumes the retained/replayed operand slots exactly as J^T does; the
 * canonical extended_step, reverse_step and replay scheduling are unchanged.
 * Per cell: w += ((VXX^2 + VYX^2) + VXY^2) + VYY^2 with explicitly rounded
 * FP64 operations, the expression order of
 * src/PSV/elastic_psv_illumination_accumulate.h. */
__global__ static void illumination_accumulate(size_t cells,const float *q,double *w) {
 size_t t=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(t>=cells)return;
 double vxx=(double)q[t],vyx=(double)q[cells+t],vxy=(double)q[2*cells+t],vyy=(double)q[3*cells+t];
 double s=__dmul_rn(vxx,vxx);
 s=__dadd_rn(s,__dmul_rn(vyx,vyx));
 s=__dadd_rn(s,__dmul_rn(vxy,vxy));
 s=__dadd_rn(s,__dmul_rn(vyy,vyy));
 w[t]=__dadd_rn(w[t],s);
}
/* A-2 class maps, order of src/PSV/elastic_psv_illumination_accumulate.h. */
__global__ static void illumination_classes(size_t cells,const float *q,double *wl,double *wm) {
 size_t t=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(t>=cells)return;
 double vxx=(double)q[t],vyx=(double)q[cells+t],vxy=(double)q[2*cells+t],vyy=(double)q[3*cells+t];
 double a=__dadd_rn(vxx,vyy),u=__dadd_rn(vxy,vyx);
 wl[t]=__dadd_rn(wl[t],__dmul_rn(2.0,__dmul_rn(a,a)));
 double s=__dmul_rn(4.0,__dmul_rn(vxx,vxx));
 s=__dadd_rn(s,__dmul_rn(4.0,__dmul_rn(vyy,vyy)));
 s=__dadd_rn(s,__dmul_rn(u,u));
 wm[t]=__dadd_rn(wm[t],s);
}
static bool illumination_classes_step(denise_cuda_m9 *c,const float *slot,double *wl,double *wm) {
 if(!gate("illumination classes launch"))return false;
 illumination_classes<<<blocks(c->v.cells),128>>>(c->v.cells,slot,wl,wm);
 return launch_check();
}
extern "C" int denise_cuda_m9_illumination_classes(denise_cuda_m9 *c,double *wl_out,double *wm_out,size_t cells) {
 begin();
 if(!c || !c->d.prepared || !c->valid || !wl_out || !wm_out || cells!=c->v.cells) {
  error("M9 CUDA class illumination requires a prepared valid context and exact cell count");return finish_failure(c);
 }
 double *w=NULL,*tmp=NULL;size_t bytes;bool ok;
 if(!mul(cells,2*sizeof(double),bytes)){error("M9 CUDA class illumination size overflow");return finish_failure(c);}
 ok=select(c) && gate("class illumination device allocation") && CUDA(cudaMalloc(&w,bytes));
 if(ok){device_owned+=bytes;ok=CUDA(cudaMemset(w,0,bytes));}
 if(ok && c->replay) {
  M9Replay &p=*c->replay;c->replay_diag.replayed_forward_steps=0;
  for(int s=0;s<p.d.effective_segments && ok;s++) {
   ok=replay_segment(c,s);
   int start=p.schedule[2*s],end=p.schedule[2*s+1];
   for(int t=start;t<end && ok;t++)ok=illumination_classes_step(c,c->v.strain+(size_t)(t-start)*4*cells,w,w+cells);
  }
 } else for(int t=0;t<c->v.nt && ok;t++)ok=illumination_classes_step(c,c->v.strain+(size_t)t*4*cells,w,w+cells);
 if(ok)ok=CUDA(cudaDeviceSynchronize());
 if(ok){tmp=(double *)m9_host_calloc(bytes,1);ok=tmp && copy_out(tmp,w,bytes);}
 if(ok){memcpy(wl_out,tmp,bytes/2);memcpy(wm_out,tmp+cells,bytes/2);}
 m9_host_free(tmp);
 if(w){if(!checked(cudaFree(w),"free class illumination"))ok=false;else device_owned-=bytes;}
 return ok?0:finish_failure(c);
}
static bool illumination_step(denise_cuda_m9 *c,const float *slot,double *w) {
 if(!gate("illumination accumulate launch"))return false;
 illumination_accumulate<<<blocks(c->v.cells),128>>>(c->v.cells,slot,w);
 return launch_check();
}
/* Per-shot W after a prepared migration context; FULL reads the retained
 * trajectory, replay regenerates each segment once (NT replayed steps). */
extern "C" int denise_cuda_m9_illumination(denise_cuda_m9 *c,double *out,size_t cells) {
 begin();
 if(!c || !c->d.prepared || !c->valid || !out || cells!=c->v.cells) {
  error("M9 CUDA illumination requires a prepared valid context and exact cell count");return finish_failure(c);
 }
 double *w=NULL,*tmp=NULL;size_t bytes;bool ok;
 if(!mul(cells,sizeof(double),bytes)){error("M9 CUDA illumination size overflow");return finish_failure(c);}
 ok=select(c) && gate("illumination device allocation") && CUDA(cudaMalloc(&w,bytes));
 if(ok){device_owned+=bytes;ok=CUDA(cudaMemset(w,0,bytes));}
 if(ok && c->replay) {
  M9Replay &p=*c->replay;c->replay_diag.replayed_forward_steps=0;
  for(int s=0;s<p.d.effective_segments && ok;s++) {
   ok=replay_segment(c,s);
   int start=p.schedule[2*s],end=p.schedule[2*s+1];
   for(int t=start;t<end && ok;t++)ok=illumination_step(c,c->v.strain+(size_t)(t-start)*4*cells,w);
  }
 } else for(int t=0;t<c->v.nt && ok;t++)ok=illumination_step(c,c->v.strain+(size_t)t*4*cells,w);
 if(ok)ok=CUDA(cudaDeviceSynchronize());
 if(ok){tmp=(double *)m9_host_calloc(bytes,1);ok=tmp && copy_out(tmp,w,bytes);}
 if(ok)memcpy(out,tmp,bytes);
 m9_host_free(tmp);
 if(w){if(!checked(cudaFree(w),"free illumination"))ok=false;else device_owned-=bytes;}
 return ok?0:finish_failure(c);
}
