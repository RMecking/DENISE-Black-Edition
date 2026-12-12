/* FWI-OBJECTIVE-ONLY-01 test probe: linked into a copy of the program with
 * -Wl,--wrap=visco_sh_exact_objective_gradient.  It prints the objective of
 * every gradient evaluation of the FWI driver (L2t[1], which the misfit log
 * holds with seven digits) with all digits and changes nothing. */
#include "fd.h"

int __real_visco_sh_exact_objective_gradient(
        const struct visco_sh_exact_multi_shot_request *request,
        struct visco_sh_exact_multi_shot_result *result);

int __wrap_visco_sh_exact_objective_gradient(
        const struct visco_sh_exact_multi_shot_request *request,
        struct visco_sh_exact_multi_shot_result *result) {
    extern int MYID;
    int status = __real_visco_sh_exact_objective_gradient(request, result);
    if (MYID == 0) {
        printf("OO-PROBE gradient status %d objective %.17g\n", status,
               status == 0 ? result->objective : 0.0);
        fflush(stdout);
    }
    return status;
}
