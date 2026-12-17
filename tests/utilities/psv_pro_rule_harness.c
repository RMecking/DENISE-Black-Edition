/* PSV-PRO-01: harness for visco_psv_exact_pro_stagnated
 * (src/PSV/visco_psv_exact_linesearch.c, docs/psv_p2c.md 3a).
 * Reads one call per line from stdin and prints one result per line:
 *   check <pro> <min_iter> <k> <J1> ... <Jk>
 *       J1..Jk are recorded in order into an empty stage history, then the
 *       rule is evaluated once for iteration k
 *       -> <stop 0|1> <relative decrease, %.17g, or nan>
 *   stage <pro> <min_iter> <J1> ... <Jn>
 *       an empty stage history; after each J(k) is recorded the rule is
 *       evaluated for k, as after each accepted step of the exact path
 *       -> <first k that ends the stage, or 0>
 * A J token "-" leaves iteration k unrecorded; "nan" and "inf" are read as
 * such.  pro is rounded to FP32 as the PRO input. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "visco_psv_exact_linesearch.h"

static int read_value(const char *token, double *value){
    char *end;
    if(!strcmp(token,"-")) return 0;
    *value=strtod(token,&end);
    if(end==token || *end){ fprintf(stderr,"bad value: %s\n",token); exit(1); }
    return 1;
}

int main(void){
    char line[4096];
    while(fgets(line,sizeof line,stdin)){
        char *tok[256];
        int n=0,k;
        char *t=strtok(line," \t\r\n");
        while(t && n<256){ tok[n++]=t; t=strtok(NULL," \t\r\n"); }
        if(n==0) continue;
        if(!strcmp(tok[0],"check") && n>=4){
            float pro=(float)strtod(tok[1],NULL);
            int min_iter=atoi(tok[2]),iteration=atoi(tok[3]);
            struct fwi_misfit_history h;
            double decrease=0.0,value;
            int stop;
            if(n!=4+iteration){ fprintf(stderr,"check needs k values\n"); return 1; }
            memset(&h,0,sizeof h);
            for(k=1;k<=iteration;k++)
                if(read_value(tok[3+k],&value)) fwi_misfit_record(&h,k,value);
            stop=visco_psv_exact_pro_stagnated(&h,iteration,min_iter,pro,&decrease);
            if(visco_psv_exact_pro_stagnated(&h,iteration,min_iter,pro,NULL)!=stop){
                fprintf(stderr,"NULL output changes the decision\n"); return 2;
            }
            if(isnan(decrease)) printf("%d nan\n",stop);
            else printf("%d %.17g\n",stop,decrease);
        } else if(!strcmp(tok[0],"stage") && n>=3){
            float pro=(float)strtod(tok[1],NULL);
            int min_iter=atoi(tok[2]),first=0;
            struct fwi_misfit_history h;
            double value;
            memset(&h,0,sizeof h);
            for(k=1;k<=n-3;k++){
                if(read_value(tok[2+k],&value)) fwi_misfit_record(&h,k,value);
                if(visco_psv_exact_pro_stagnated(&h,k,min_iter,pro,NULL)){ first=k; break; }
            }
            printf("%d\n",first);
        } else {
            fprintf(stderr,"bad call: %s\n",tok[0]);
            return 1;
        }
    }
    return 0;
}
