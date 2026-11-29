/* PSV-P-2c: harness for the decision rules in src/PSV/visco_psv_exact_linesearch.c.
 * Reads one call per line from stdin and prints one result per line:
 *   alpha <eps> <adaptive> <factor> <iteration> <previous> -> <initial alpha, %.17g>
 *   failure <vpvs> <trials> <valid> <moved> <descending>   -> <state> <subcase>
 *   continues <state> <fail_next_stage>                    -> <0|1>
 *   failed <state>                                         -> <0|1>
 *   state <state>                                          -> <name>
 *   stop <subcase>                                         -> <name>
 * eps and factor are rounded to FP32 as in the production call site. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "visco_psv_exact_linesearch.h"

int main(void){
    char line[512], name[32];
    while(fgets(line,sizeof line,stdin)){
        double a=0.0,b=0.0,c=0.0,d=0.0,e=0.0;
        int n=sscanf(line,"%31s %lf %lf %lf %lf %lf",name,&a,&b,&c,&d,&e);
        if(n<1) continue;
        if(!strcmp(name,"alpha") && n==6){
            printf("%.17g\n",visco_psv_exact_ls_initial_alpha((float)a,(int)b,(float)c,
                                                              (int)d,e));
        } else if(!strcmp(name,"failure") && n==6){
            int sub=-1;
            int state=visco_psv_exact_ls_failure_state((int)a,(int)b,(int)c,(int)d,(int)e,&sub);
            int again=visco_psv_exact_ls_failure_state((int)a,(int)b,(int)c,(int)d,(int)e,NULL);
            if(again!=state){ fprintf(stderr,"NULL subcase changes the state\n"); return 2; }
            printf("%d %d\n",state,sub);
        } else if(!strcmp(name,"continues") && n==3){
            printf("%d\n",visco_psv_exact_stage_continues((int)a,(int)b));
        } else if(!strcmp(name,"failed") && n==2){
            printf("%d\n",visco_psv_exact_stage_is_failure((int)a));
        } else if(!strcmp(name,"state") && n==2){
            printf("%s\n",visco_psv_exact_stage_state_name((int)a));
        } else if(!strcmp(name,"stop") && n==2){
            printf("%s\n",visco_psv_exact_stop_name((int)a));
        } else {
            fprintf(stderr,"bad call: %s",line);
            return 1;
        }
    }
    return 0;
}
