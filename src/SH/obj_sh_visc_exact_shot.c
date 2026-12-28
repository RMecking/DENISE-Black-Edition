/* Inactive exact viscoelastic SH single-shot objective evaluator. */

#include "fd.h"
#include "exact_sh_receivers.h"
#include "exact_sh_misfit.h"

static int exact_objective_shot_preflight(
        const struct visco_sh_exact_objective_shot_request *request,
        const struct visco_sh_exact_objective_shot_result *result) {
    extern int DTINV, LNORM, GRAD_FORM, N_ORDER, TIMEWIN, OFFSET_MUTE, TIME_FILT;
    extern int TRKILL, NX, NY, NT, L, INVMAT1, SEISMO;

    if ((request == NULL) || (result == NULL)) return -1;
    if ((request->wave == NULL) || (request->pml == NULL) ||
            (request->material == NULL) || (request->fwi == NULL) ||
            (request->mpi == NULL) || (request->seismogram == NULL) ||
            (request->legacy_fwi_seismogram == NULL) ||
            (request->acquisition == NULL) || (request->hc == NULL) ||
            (request->dtinv_help == NULL) || (request->ns != NT) ||
            (request->nrec_local < 0) || (request->nsrc_local < 0) ||
            (NX < 1) || (NY < 1) || (L < 1) ||
            ((INVMAT1 != 1) && (INVMAT1 != 3)) || (DTINV != 1) ||
            ((LNORM != 2) && (LNORM != 5) && !exact_sh_agc(LNORM)) || (GRAD_FORM != 2) ||
            (N_ORDER != 0) || (TRKILL != 0) || (SEISMO != 1)) return -1;
    /* SH-S4: normalized cross-correlation per trace (0) or shot (1). */
    if (exact_sh_agc(LNORM) && !exact_sh_agc_valid(request->agc.half_samples,
            request->agc.floor_rel, NT)) return -1;
    if ((LNORM == 5) && (((request->ncc_scope != 0) && (request->ncc_scope != 1)) ||
            !isfinite(request->ncc_floor) || !(request->ncc_floor > 0.0)))
        return -1;
    /* SH-S2: weights are supplied exactly when a data-space operator is on
     * (window, mask, or the excluded last sample under TIME_FILT = 1). */
    if (request->windows == NULL) {
        if (((TIME_FILT == 1) || (TIMEWIN != 0) || (OFFSET_MUTE != 0)) !=
                (request->data_weight != NULL))
            return -1;
    } else if ((TIMEWIN != 0) ||
            /* SH-FENSTER-01: windows of a table instead of that of TIMEWIN;
             * they always need weights. */
            !exact_sh_windows_valid(request->windows->count, request->windows->factor,
                    request->windows->trace, request->data_weight, LNORM,
                    request->ncc_scope))
        return -1;
    if (!exact_sh_local_receivers_valid(request->acquisition->recpos_loc,
            request->nrec_local, request->seismogram->sectionvz,
            request->observed_vz)) return -1;
    if ((request->nsrc_local > 0) &&
            ((request->acquisition->srcpos_loc == NULL) ||
             (request->acquisition->signals == NULL))) return -1;
    return 0;
}

int visco_sh_exact_objective_shot(
        const struct visco_sh_exact_objective_shot_request *request,
        struct visco_sh_exact_objective_shot_result *result) {
    extern int NT, LNORM;
    double local_objective = 0.0, global_objective = 0.0;
    int i, n, status;

    status = exact_sh_collective_status(denise_sh_group_comm(), "objective shot preflight",
            exact_objective_shot_preflight(request, result));
    if (status != 0) return status;

    /* Share the exact-gradient bridge's physical forward stepping.  Mode 2
     * samples receivers without trajectory capture or gradient storage. */
    sh_visc(request->wave, request->pml, request->material, request->fwi,
            request->mpi, request->seismogram,
            request->legacy_fwi_seismogram, request->acquisition, request->hc,
            request->ishot, request->nshots, request->nsrc_local, request->ns,
            request->nrec_local, request->source_energy,
            request->receiver_energy, request->hin, request->dtinv_help, 2,
            request->request_send, request->request_receive);

    /* Intentionally identical to the exact-gradient bridge: modeled minus
     * observed, with the same chronological sample indexing and 0.5*r^2;
     * with SH-S2 data weights 0.5*(w*r)^2 for sample n+1.  SH-S4: LNORM 5
     * forms the normalized cross-correlation over the same samples. */
    if (exact_sh_agc(LNORM)) {
        if (exact_sh_agc_shot_cached(denise_sh_group_comm(), request->ishot, LNORM,
                request->agc.half_samples,
                request->agc.floor_rel, request->nrec_local, NT,
                request->seismogram->sectionvz, request->observed_vz,
                request->data_weight, NULL, &local_objective) != 0)
            return exact_sh_abort_phase(denise_sh_group_comm(), "SH-S4b AGC reduction", -2);
    } else if (request->windows != NULL) {
        if (exact_sh_ncc_windows_shot(denise_sh_group_comm(), request->ncc_floor,
                request->windows->count, request->windows->factor,
                request->nrec_local, NT, request->seismogram->sectionvz,
                request->observed_vz, request->data_weight, NULL,
                request->windows->trace, &local_objective) != 0)
            return exact_sh_abort_phase(denise_sh_group_comm(), "SH-FENSTER-01 shot misfit reduction", -2);
    } else if (LNORM == 5) {
        if (exact_sh_ncc_shot(denise_sh_group_comm(), request->ncc_scope,
                request->ncc_floor, request->nrec_local, NT,
                request->seismogram->sectionvz, request->observed_vz,
                request->data_weight, NULL, &local_objective) != 0)
            return exact_sh_abort_phase(denise_sh_group_comm(), "SH-S4 shot misfit reduction", -2);
    } else if (request->data_weight == NULL) {
        for (n = 1; n < NT; ++n) {
            for (i = 0; i < request->nrec_local; ++i) {
                double residual =
                        request->seismogram->sectionvz[i + 1][n + 1] -
                        request->observed_vz[i + 1][n + 1];
                local_objective += 0.5 * residual * residual;
            }
        }
    } else {
        for (n = 1; n < NT; ++n) {
            for (i = 0; i < request->nrec_local; ++i) {
                double residual =
                        request->seismogram->sectionvz[i + 1][n + 1] -
                        request->observed_vz[i + 1][n + 1];
                double weighted =
                        request->data_weight[(size_t)i * NT + n] * residual;
                local_objective += 0.5 * weighted * weighted;
            }
        }
    }
    if (MPI_Allreduce(&local_objective, &global_objective, 1, MPI_DOUBLE,
                      MPI_SUM, denise_sh_group_comm()) != MPI_SUCCESS)
        return exact_sh_abort_phase(denise_sh_group_comm(), "shot objective reduction", -2);

    result->objective = global_objective;
    return 0;
}
