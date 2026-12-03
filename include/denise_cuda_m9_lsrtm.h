#ifndef DENISE_CUDA_M9_LSRTM_H
#define DENISE_CUDA_M9_LSRTM_H
#include "denise_elastic_psv_lsrtm.h"
#ifdef __cplusplus
extern "C" {
#endif
/* A-2 LSRTM on CUDA with FULL trajectory storage per shot (single rank).
 * Same request/options/result as denise_elastic_psv_lsrtm(). */
int denise_cuda_m9_lsrtm(const struct denise_elastic_psv_migration_request *,
                         const struct denise_elastic_psv_lsrtm_options *,
                         struct denise_elastic_psv_lsrtm_result *);
#ifdef __cplusplus
}
#endif
#endif
