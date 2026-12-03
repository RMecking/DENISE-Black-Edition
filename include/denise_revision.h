#ifndef DENISE_REVISION_H
#define DENISE_REVISION_H

/* Git commit of the source tree the binary was built from ("-dirty" when the
 * tree had uncommitted changes, "unknown" without git metadata). */
const char *denise_revision(void);

#endif
