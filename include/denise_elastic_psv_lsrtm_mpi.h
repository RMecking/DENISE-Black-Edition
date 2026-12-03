#ifndef DENISE_ELASTIC_PSV_LSRTM_MPI_H
#define DENISE_ELASTIC_PSV_LSRTM_MPI_H
#include "denise_elastic_psv_lsrtm.h"
#include "denise_elastic_psv_born_mpi.h"
/* A-2 collective LSRTM: request models, shot data, options->taper and
 * options->mu are OWNED/local; geometry is global. Result arrays are owned
 * tiles. Every rank calls with identical scalars and shot order. */
int denise_elastic_psv_lsrtm_mpi(
    const struct denise_elastic_psv_migration_request *request, MPI_Comm comm, int px, int py,
    const struct denise_elastic_psv_lsrtm_options *options,
    struct denise_elastic_psv_lsrtm_result *result);
#endif
