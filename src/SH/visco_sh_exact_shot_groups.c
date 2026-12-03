/* SH-K8: shot groups of the exact viscoelastic SH FWI.
 *
 * G = NCOLORS groups of NPROCX x NPROCY processes (src/denise.c).  Every
 * group holds the full model and computes the model-space work redundantly
 * on its group communicator; only the shots are distributed.  Shot ishot
 * (1-based) belongs to group (ishot-1) % G and is computed in round
 * (ishot-1) / G.  After each round the processes of one subdomain (one
 * DOMAIN_COMM, rank = group index) exchange the per-shot contributions of
 * the round, and every process adds them in shot order 1, 2, 3, ...  The
 * sums are therefore bitwise independent of G.
 * Contract: docs/sh_k8_shot_parallel_contract.md. */

#include "fd.h"
#include "exact_sh_collective.h"

MPI_Comm visco_sh_exact_shot_comm_impl(void) {
    extern MPI_Comm SHOT_COMM;
    return (SHOT_COMM == (MPI_Comm)0) ? MPI_COMM_WORLD : SHOT_COMM;
}

int visco_sh_exact_group_count_impl(void) {
    extern int NCOLORS;
    extern MPI_Comm DOMAIN_COMM;
    if (DOMAIN_COMM == (MPI_Comm)0) return 1;   /* unit harnesses */
    return NCOLORS > 0 ? NCOLORS : 1;
}

int visco_sh_exact_group_index_impl(void) {
    extern int COLOR;
    return visco_sh_exact_group_count_impl() > 1 ? COLOR : 0;
}

/* Collective over DOMAIN_COMM (every rank of every group, once per round).
 * heads[g*nhead + k] and all_fields[g*nfield + n] receive the contribution
 * of group g.  With one group this is a copy.  Returns 0 or -2. */
int visco_sh_exact_round_gather_impl(const double *head, int nhead, double *heads,
                                const float *fields, int nfield, float *all_fields) {
    extern MPI_Comm DOMAIN_COMM;
    int groups = visco_sh_exact_group_count_impl();
    if ((nhead < 1) || (nfield < 0) || (head == NULL) || (heads == NULL) ||
            ((nfield > 0) && ((fields == NULL) || (all_fields == NULL))))
        return -1;
    if (groups == 1) {
        memcpy(heads, head, (size_t)nhead * sizeof(double));
        if (nfield > 0) memcpy(all_fields, fields, (size_t)nfield * sizeof(float));
        return 0;
    }
    if (MPI_Allgather((void *)head, nhead, MPI_DOUBLE, heads, nhead, MPI_DOUBLE,
                      DOMAIN_COMM) != MPI_SUCCESS)
        return exact_sh_abort_phase(DOMAIN_COMM, "shot-group round exchange", -2);
    if ((nfield > 0) &&
            (MPI_Allgather((void *)fields, nfield, MPI_FLOAT, all_fields, nfield, MPI_FLOAT,
                           DOMAIN_COMM) != MPI_SUCCESS))
        return exact_sh_abort_phase(DOMAIN_COMM, "shot-group round exchange", -2);
    return 0;
}
