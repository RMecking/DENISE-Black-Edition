/* SH-S4 unit harness for src/SH/exact_sh_misfit.h (tests/test_sh_s4_robust_misfits.py).
 *
 * Usage: mpiexec -n P sh_s4_ncc_harness <input> <output>
 * Input (native endianness): int scope, ntr, nt, has_w; double floor;
 *   float syn[ntr*nt], float obs[ntr*nt], (has_w) double w[ntr*nt]; trace i,
 *   sample k (1-based) at index i*nt + k-1.
 * The traces are split into contiguous blocks over the P ranks (rank r owns
 * a different number of receivers, possibly none), as the receivers of the
 * subdomains of a shot group.
 * Output (rank 0): double J, double bar[ntr*nt] in the input layout. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include "exact_sh_misfit.h"

static float **rows(float *flat, int ntr, int nt) {
    /* DENISE layout [1..ntr][1..nt] over the flat block */
    float **m = (float **)malloc((size_t)(ntr + 1) * sizeof(float *));
    int i;
    for (i = 0; i < ntr; ++i) m[i + 1] = flat + (size_t)i * nt - 1;
    return m;
}

int main(int argc, char **argv) {
    int rank, size, head[4], scope, ntr, nt, has_w, first, count, i, n, status;
    double floor_rel, local_objective = 0.0, objective = 0.0;
    float *syn, *obs;
    double *w = NULL, *bar_local = NULL, *bar_all, *bar_sum;
    FILE *fp;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (argc != 3) { if (rank == 0) fprintf(stderr, "usage\n"); MPI_Abort(MPI_COMM_WORLD, 2); }
    fp = fopen(argv[1], "rb");
    if ((fp == NULL) || (fread(head, sizeof(int), 4, fp) != 4) ||
            (fread(&floor_rel, sizeof(double), 1, fp) != 1)) MPI_Abort(MPI_COMM_WORLD, 3);
    scope = head[0]; ntr = head[1]; nt = head[2]; has_w = head[3];
    syn = (float *)malloc((size_t)ntr * nt * sizeof(float));
    obs = (float *)malloc((size_t)ntr * nt * sizeof(float));
    if (fread(syn, sizeof(float), (size_t)ntr * nt, fp) != (size_t)ntr * nt ||
            fread(obs, sizeof(float), (size_t)ntr * nt, fp) != (size_t)ntr * nt)
        MPI_Abort(MPI_COMM_WORLD, 3);
    if (has_w) {
        w = (double *)malloc((size_t)ntr * nt * sizeof(double));
        if (fread(w, sizeof(double), (size_t)ntr * nt, fp) != (size_t)ntr * nt)
            MPI_Abort(MPI_COMM_WORLD, 3);
    }
    fclose(fp);

    /* uneven contiguous blocks: rank r gets traces [first, first+count) */
    first = (int)(((long)ntr * rank * rank) / ((long)size * size));
    count = (int)(((long)ntr * (rank + 1) * (rank + 1)) / ((long)size * size)) - first;
    {
        float **s = rows(syn + (size_t)first * nt, count, nt);
        float **d = rows(obs + (size_t)first * nt, count, nt);
        if (count > 0) bar_local = (double *)calloc((size_t)nt * count, sizeof(double));
        status = exact_sh_ncc_shot(MPI_COMM_WORLD, scope, floor_rel, count, nt, s, d,
                                   w == NULL ? NULL : w + (size_t)first * nt, bar_local,
                                   &local_objective);
        free(s); free(d);
    }
    if (status != 0) MPI_Abort(MPI_COMM_WORLD, 4);
    MPI_Reduce(&local_objective, &objective, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    bar_all = (double *)calloc((size_t)ntr * nt, sizeof(double));
    bar_sum = (double *)calloc((size_t)ntr * nt, sizeof(double));
    for (i = 0; i < count; ++i)
        for (n = 0; n < nt; ++n)
            bar_all[(size_t)(first + i) * nt + n] = bar_local[(size_t)n * count + i];
    MPI_Reduce(bar_all, bar_sum, ntr * nt, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        fp = fopen(argv[2], "wb");
        if ((fp == NULL) || (fwrite(&objective, sizeof(double), 1, fp) != 1) ||
                (fwrite(bar_sum, sizeof(double), (size_t)ntr * nt, fp) != (size_t)ntr * nt))
            MPI_Abort(MPI_COMM_WORLD, 5);
        fclose(fp);
    }
    free(bar_local); free(bar_all); free(bar_sum); free(w); free(syn); free(obs);
    MPI_Finalize();
    return 0;
}
