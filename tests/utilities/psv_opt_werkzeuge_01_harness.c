/* PSV-OPT-WERKZEUGE-01: line-oriented harness of the pure helpers in
 * src/PSV/visco_psv_exact_opt_tools.c (no MPI, no wave propagation).
 *
 *   topo z L f p clip              -> %a of the W1 weight
 *   line gi gj xmin xmax           -> %a of the W2 receiver-line term
 *   vertex x0 f0 x1 f1 x2 f2       -> "ok %a" or "no"
 *   begin j0 factor                -> "begin"
 *   trial alpha ev objective acc   -> "next %a phase best" or "end best"
 *
 * Numbers are read with strtod, so hexadecimal floats are exact. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "visco_psv_exact_opt_tools.h"

static double num(const char *token){ return token ? strtod(token, NULL) : 0.0; }

int main(void){
    char line[1024];
    struct visco_psv_exact_ls_parabola state;
    visco_psv_exact_ls_parabola_begin(&state, 0.0, 2.0);
    while(fgets(line, sizeof(line), stdin)){
        char *word = strtok(line, " \t\r\n"), *t[6];
        int k;
        if(!word) continue;
        for(k = 0; k < 6; k++) t[k] = strtok(NULL, " \t\r\n");
        if(strcmp(word, "topo") == 0){
            printf("%a\n", (double)visco_psv_exact_topo_weight(num(t[0]), num(t[1]),
                   num(t[2]), num(t[3]), num(t[4])));
        } else if(strcmp(word, "line") == 0){
            printf("%a\n", (double)visco_psv_exact_receiver_line_term((int)num(t[0]),
                   (int)num(t[1]), num(t[2]), num(t[3])));
        } else if(strcmp(word, "vertex") == 0){
            double v = 0.0;
            if(visco_psv_exact_ls_parabola_vertex(num(t[0]), num(t[1]), num(t[2]),
                    num(t[3]), num(t[4]), num(t[5]), &v)) printf("ok %a\n", v);
            else printf("no\n");
        } else if(strcmp(word, "begin") == 0){
            visco_psv_exact_ls_parabola_begin(&state, num(t[0]), num(t[1]));
            printf("begin\n");
        } else if(strcmp(word, "trial") == 0){
            double next = 0.0;
            if(visco_psv_exact_ls_parabola_next(&state, num(t[0]), (int)num(t[1]),
                    num(t[2]), (int)num(t[3]), &next))
                printf("next %a %d %d\n", next, state.phase, state.best);
            else printf("end %d\n", state.best);
        } else {
            printf("unknown\n");
        }
        fflush(stdout);
    }
    return 0;
}
