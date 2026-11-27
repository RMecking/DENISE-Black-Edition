/* PSV-P-2b: harness for the decision rules in src/PSV/visco_psv_exact_bounds.c.
 * Reads one call per line from stdin and prints one result per line:
 *   project <value> <low> <high>    -> <result> <clamped count>
 *   trial <changed> <gts>           -> <outcome>
 *   accept <J> <J0> <gts>           -> <0|1>
 *   failure <valid> <moved> <desc>  -> <reason>
 *   blocked <value> <low> <high> <g>-> <0|1>
 *   c1                              -> <Armijo constant>
 *   admissible <vp> <vs>            -> <0|1>  (H-1 vp/vs check)
 * float arguments are rounded to FP32 as in the production call sites. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "visco_psv_exact_bounds.h"

int main(void){
    char line[512], name[32];
    while(fgets(line,sizeof line,stdin)){
        double a=0.0,b=0.0,c=0.0,d=0.0;
        int n=sscanf(line,"%31s %lf %lf %lf %lf",name,&a,&b,&c,&d);
        if(n<1) continue;
        if(!strcmp(name,"project") && n==4){
            long clamped=0;
            double r=visco_psv_exact_bounds_project(a,(float)b,(float)c,&clamped);
            double s=visco_psv_exact_bounds_project(a,(float)b,(float)c,NULL);
            if(r!=s && !(r!=r && s!=s)){ fprintf(stderr,"NULL counter changes the result\n"); return 2; }
            printf("%.17g %ld\n",r,clamped);
        } else if(!strcmp(name,"trial") && n==3){
            printf("%d\n",visco_psv_exact_bounds_trial((long)a,b));
        } else if(!strcmp(name,"accept") && n==4){
            printf("%d\n",visco_psv_exact_bounds_accept(a,b,c));
        } else if(!strcmp(name,"failure") && n==4){
            printf("%d\n",visco_psv_exact_bounds_failure((int)a,(int)b,(int)c));
        } else if(!strcmp(name,"blocked") && n==5){
            printf("%d\n",visco_psv_exact_bounds_blocked((float)a,(float)b,(float)c,(float)d));
        } else if(!strcmp(name,"admissible") && n==3){
            printf("%d\n",visco_psv_exact_bounds_admissible((float)a,(float)b));
        } else if(!strcmp(name,"c1") && n==1){
            printf("%.17g\n",VISCO_PSV_EXACT_BOUNDS_C1);
        } else {
            fprintf(stderr,"bad call: %s",line);
            return 2;
        }
    }
    return 0;
}
