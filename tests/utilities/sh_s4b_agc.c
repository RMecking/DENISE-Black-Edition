/* SH-S4b scalar example from docs/sh_s4b_agc_l2.md. */
#include "exact_sh_misfit.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    float x[][7] = {{0,99,4,1,9,2,4}, {0}, {0,99,1,2,3,4,5}, {0,99,1,2,3,4,5}};
    float d[][7] = {{0,99,2,2,9,0,3}, {0,99,1,1,1,1,1}, {0}, {0,99,1,2,3,4,5}};
    double w[][6] = {{1,.5,1,0,1,1}, {1,1,1,1,1,1}, {1,1,1,1,1,1}, {0}};
    float *syn[5], *obs[5];
    double bar[24], j, step;
    int rank, size, i, n, first, nr;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    first = 4*rank/size;
    nr = 4*(rank+1)/size - first;
    step = atof(argv[2]);
    for (i = 0; i < nr; ++i) {
        syn[i+1] = x[first+i];
        obs[i+1] = d[first+i];
        for (n = 0; n < 6; ++n) {
            syn[i+1][n+1] += step*(n+1+first+i);
            if (atoi(argv[3])) obs[i+1][n+1] = 0;
        }
    }
    if (exact_sh_agc_shot(MPI_COMM_WORLD, atoi(argv[1]), 1, .25, nr, 6,
                          syn, obs, w[first], bar, &j)) MPI_Abort(MPI_COMM_WORLD, 1);
    for (i = 0; i < nr; ++i)
        printf("%d %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", first+i,
               i ? 0.0 : j, bar[i], bar[nr+i], bar[2*nr+i], bar[3*nr+i],
               bar[4*nr+i], bar[5*nr+i]);
    MPI_Finalize();
    return 0;
}
