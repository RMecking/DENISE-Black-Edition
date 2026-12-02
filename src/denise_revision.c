/* Program state recorded in result files (A-2, docs/abb_a2_lsrtm.md).
 * "unknown" unless DENISE_REVISION is given on the make command line
 * (make DENISE_REVISION=<commit>); the build never queries git. */
#include "denise_revision.h"

#ifndef DENISE_REVISION
#define DENISE_REVISION "unknown"
#endif

const char *denise_revision(void) {
    return DENISE_REVISION;
}
