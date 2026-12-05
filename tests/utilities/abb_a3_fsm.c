/* First-order fast sweeping eikonal solver, |grad T| = 1/v on a regular grid.
 * usage: fsm nx nz h vel.bin src_ix src_iz out.bin   (vel, out: float64, [iz][ix]) */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
int main(int argc,char**argv){
  int nx=atoi(argv[1]),nz=atoi(argv[2]); double h=atof(argv[3]);
  int sx=atoi(argv[5]),sz=atoi(argv[6]); size_t n=(size_t)nx*nz;
  double*v=malloc(n*8),*T=malloc(n*8); FILE*f=fopen(argv[4],"rb"); fread(v,8,n,f); fclose(f);
  for(size_t p=0;p<n;p++)T[p]=1e30;
  int R=4; for(int j=sz-R;j<=sz+R;j++)for(int i=sx-R;i<=sx+R;i++){ if(i<0||j<0||i>=nx||j>=nz)continue;
    double r=h*sqrt((double)(i-sx)*(i-sx)+(double)(j-sz)*(j-sz)); double vs=0.5*(v[(size_t)j*nx+i]+v[(size_t)sz*nx+sx]);
    T[(size_t)j*nx+i]=r/vs; }
  for(int it=0;it<6;it++){ double change=0;
   for(int s=0;s<4;s++){ int di=(s&1)?-1:1,dj=(s&2)?-1:1;
    for(int jj=0;jj<nz;jj++){ int j=dj>0?jj:nz-1-jj;
     for(int ii=0;ii<nx;ii++){ int i=di>0?ii:nx-1-ii; size_t p=(size_t)j*nx+i;
      double a=fmin(i>0?T[p-1]:1e30,i<nx-1?T[p+1]:1e30), b=fmin(j>0?T[p-nx]:1e30,j<nz-1?T[p+nx]:1e30);
      double fh=h/v[p],t;
      if(fabs(a-b)>=fh) t=fmin(a,b)+fh; else t=0.5*(a+b+sqrt(2*fh*fh-(a-b)*(a-b)));
      if(t<T[p]){ change=fmax(change,T[p]-t); T[p]=t; } } } }
   if(change<1e-12)break; }
  f=fopen(argv[7],"wb"); fwrite(T,8,n,f); fclose(f); return 0; }
