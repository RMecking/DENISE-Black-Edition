/* Program state recorded in result files (A-2, docs/abb_a2_lsrtm.md).
 * The Makefile passes the git commit of the source tree at build time;
 * a build without git metadata (for example from `git archive`) reports
 * "unknown" unless DENISE_REVISION is given on the make command line. */
#include "denise_revision.h"

#ifndef DENISE_REVISION
#define DENISE_REVISION "unknown"
#endif

const char *denise_revision(void) {
    return DENISE_REVISION;
}
