/* Inactive exact viscoelastic SH multi-shot objective-only wrapper. */

#include "fd.h"
#include "exact_sh_receivers.h"
#include "exact_sh_data_ops.h"
#include "exact_sh_misfit.h"

static int exact_objective_multi_preflight(
        const struct visco_sh_exact_multi_shot_request *request) {
    extern int DTINV, LNORM, GRAD_FORM, N_ORDER, TIMEWIN, OFFSET_MUTE;
    extern int TRKILL, NX, NY, NT, L, INVMAT1, SEISMO, EPRECOND;
    extern int SWS_TAPER_CIRCULAR_PER_SHOT, TIME_FILT, INV_STF;
    extern int QUELLTYPB, READREC, RUN_MULTIPLE_SHOTS;
    int status;

    if ((request == NULL) || (request->wave == NULL) ||
            (request->pml == NULL) || (request->material == NULL) ||
            (request->fwi == NULL) || (request->mpi == NULL) ||
            (request->seismogram == NULL) ||
            (request->legacy_fwi_seismogram == NULL) ||
            (request->acquisition == NULL) || (request->hc == NULL) ||
            (request->dtinv_help == NULL) ||
            (request->acquisition->srcpos == NULL) ||
            (request->acquisition->srcpos1 == NULL) ||
            (request->nsrc < 1) || (request->ns != NT) ||
            (NX < 1) || (NY < 1) || (L < 1) ||
            ((INVMAT1 != 1) && (INVMAT1 != 3)) ||
            (DTINV != 1) || !exact_sh_s4_config_valid() ||
            (exact_sh_agc(LNORM) && !exact_sh_agc_valid(request->agc.half_samples,
                    request->agc.floor_rel, NT)) || (GRAD_FORM != 2) ||
            (N_ORDER != 0) || !exact_sh_s2_config_valid() ||
            (TRKILL != 0) || (SEISMO != 1) || (EPRECOND != 0) ||
            (SWS_TAPER_CIRCULAR_PER_SHOT != 0) ||
            ((INV_STF != 0) != visco_sh_exact_stf_active()) ||
            (QUELLTYPB == 0) || (READREC < 0) ||
            (READREC > 2) || (request->ns < 1))
        return -1;
    if (READREC != 2) {
        status = exact_sh_receiver_status(request->acquisition, request->nrec_local,
                request->nrec_global, request->seismogram->sectionvz,
                request->legacy_fwi_seismogram->sectionvzdata,
                request->legacy_fwi_seismogram->sectionread);
        if (status != 0) return status;
    }
    if ((RUN_MULTIPLE_SHOTS == 0) && (request->nsrc > 1)) return -1;
    return 0;
}

static void exact_objective_multi_map_observed(
        struct seisSHfwi *seis, const struct acq *acquisition,
        int nrec_local, int ns) {
    int i, n;

    for (i = 1; i <= nrec_local; ++i)
        for (n = 1; n <= ns; ++n)
            seis->sectionvzdata[i][n] =
                seis->sectionread[acquisition->recpos_loc[3][i]][n];
}

static void exact_objective_multi_release_dynamic_receivers(
        const struct visco_sh_exact_multi_shot_request *request,
        int nrec_local, int nrec_global) {
    struct acq *acquisition = request->acquisition;
    struct seisSH *seismogram = request->seismogram;
    struct seisSHfwi *legacy = request->legacy_fwi_seismogram;

    if (nrec_local > 0) {
        free_matrix(seismogram->sectionvz, 1, nrec_local, 1, request->ns);
        free_imatrix(acquisition->recpos_loc, 1, 3, 1, nrec_local);
    }
    /* alloc_seisSHfwi allocates these three matrices even at count zero. */
    free_matrix(legacy->sectionvzdata, 1, nrec_local, 1, request->ns);
    free_matrix(legacy->sectionvzdiff, 1, nrec_local, 1, request->ns);
    free_matrix(legacy->sectionvzdiffold, 1, nrec_local, 1, request->ns);
    free_matrix(legacy->sectionread, 1, nrec_global, 1, request->ns);
    free_ivector(acquisition->recswitch, 1, nrec_global);
    free_imatrix(acquisition->recpos, 1, 3, 1, nrec_global);
    seismogram->sectionvz = NULL;
    legacy->sectionread = NULL;
    legacy->sectionvzdata = NULL;
    legacy->sectionvzdiff = NULL;
    legacy->sectionvzdiffold = NULL;
    acquisition->recpos = NULL;
    acquisition->recpos_loc = NULL;
    acquisition->recswitch = NULL;
}

/* One shot of the objective-only wrapper on this process's group.
 * head[0] status, head[1] shot objective.  Collective on the group
 * communicator; frees every per-shot allocation. */
static void exact_objective_multi_shot(
        const struct visco_sh_exact_multi_shot_request *request, int ishot,
        int nshots, int source_columns, double head[2]) {
    extern int RUN_MULTIPLE_SHOTS, READREC, QUELLTYP, QUELLART;
    extern int ORDER_SPIKE, LNORM, NKK_SCOPE;
    extern float FC_SPIKE_1, FC_SPIKE_2;
    extern FILE *FP;
    struct visco_sh_exact_objective_shot_request shot_request;
    struct visco_sh_exact_objective_shot_result shot_result;
    MPI_Comm group = denise_sh_group_comm();
    int nsrc_local, nrec_local, nrec_global, nt, shot_status;
    double stf_phi = 0.0;
    double *data_weight = NULL;

    head[0] = 0.0; head[1] = 0.0;
    nrec_local = request->nrec_local;
    nrec_global = request->nrec_global;
    if (READREC == 2) {
        request->acquisition->recpos = receiver(FP, &nrec_global, ishot);
        shot_status = exact_sh_collective_status(group,
                "per-shot global receivers", exact_sh_global_receivers_valid(
                request->acquisition->recpos, nrec_global) ? 0 : -1);
        if (shot_status != 0) {
            if (request->acquisition->recpos != NULL)
                free_imatrix(request->acquisition->recpos, 1, 3, 1, nrec_global);
            request->acquisition->recpos = NULL;
            head[0] = (double)shot_status;
            return;
        }
        request->seismogram->sectionvz = NULL;
        request->acquisition->recswitch = ivector(1, nrec_global);
        request->acquisition->recpos_loc = splitrec(
                request->acquisition->recpos, &nrec_local, nrec_global,
                request->acquisition->recswitch);
        alloc_seisSH(nrec_local, request->ns, request->seismogram);
        alloc_seisSHfwi(nrec_local, nrec_global, request->ns,
                        request->legacy_fwi_seismogram);
        shot_status = exact_sh_collective_status(group,
                "per-shot local receivers", exact_sh_receiver_status(
                request->acquisition, nrec_local, nrec_global,
                request->seismogram->sectionvz,
                request->legacy_fwi_seismogram->sectionvzdata,
                request->legacy_fwi_seismogram->sectionread));
        if (shot_status != 0) {
            exact_objective_multi_release_dynamic_receivers(request, nrec_local, nrec_global);
            head[0] = (double)shot_status;
            return;
        }
    }

    for (nt = 1; nt <= 8; ++nt)
        request->acquisition->srcpos1[nt][1] =
            request->acquisition->srcpos[nt][ishot];
    QUELLTYP = iround(request->acquisition->srcpos[8][ishot]);
    request->acquisition->srcpos_loc = splitsrc(
            RUN_MULTIPLE_SHOTS ? request->acquisition->srcpos1
                               : request->acquisition->srcpos,
            &nsrc_local, source_columns);
    if (MPI_Barrier(group) != MPI_SUCCESS) {
        head[0] = (double)exact_sh_abort_phase(group, "objective shot barrier", -2);
        return;
    }
    if (visco_sh_exact_stf_active()) {
        /* SH-S3: the estimation yields the shot objective directly. */
        shot_status = visco_sh_exact_stf_prepare_shot(request, ishot,
                nshots, nsrc_local, nrec_local, nrec_global,
                &data_weight, &stf_phi);
    } else {
    request->acquisition->signals = wavelet(
            request->acquisition->srcpos_loc, nsrc_local, ishot);
    if ((QUELLART == 6) && (nsrc_local > 0))
        apply_tdfilt(request->acquisition->signals, nsrc_local,
                     request->ns, ORDER_SPIKE, FC_SPIKE_2, FC_SPIKE_1);

    inseis(ishot, request->legacy_fwi_seismogram->sectionread,
           nrec_global, request->ns, 2, request->iter);
    /* SH-S2: stage filter on source and observed data, data weights. */
    shot_status = exact_sh_s2_filter_shot(request->acquisition->signals,
            nsrc_local, request->legacy_fwi_seismogram->sectionread,
            nrec_global, request->ns);
    if (shot_status == 0)
        shot_status = exact_sh_s2_shot_weights(request->acquisition, ishot,
                nrec_local, nrec_global, request->ns, &data_weight);
    shot_status = exact_sh_collective_status(group,
            "objective SH-S2 data operators", shot_status);
    }
    if (shot_status == 0) {
        exact_objective_multi_map_observed(
                request->legacy_fwi_seismogram, request->acquisition,
                nrec_local, request->ns);
        memset(&shot_request, 0, sizeof(shot_request));
        memset(&shot_result, 0, sizeof(shot_result));
        shot_request.wave = request->wave;
        shot_request.pml = request->pml;
        shot_request.material = request->material;
        shot_request.fwi = request->fwi;
        shot_request.mpi = request->mpi;
        shot_request.seismogram = request->seismogram;
        shot_request.legacy_fwi_seismogram = request->legacy_fwi_seismogram;
        shot_request.acquisition = request->acquisition;
        shot_request.hc = request->hc;
        shot_request.ishot = ishot;
        shot_request.nshots = nshots;
        shot_request.nsrc_local = nsrc_local;
        shot_request.ns = request->ns;
        shot_request.nrec_local = nrec_local;
        shot_request.hin = request->hin;
        shot_request.dtinv_help = request->dtinv_help;
        shot_request.source_energy = request->source_energy;
        shot_request.receiver_energy = request->receiver_energy;
        shot_request.request_send = request->request_send;
        shot_request.request_receive = request->request_receive;
        shot_request.observed_vz =
            request->legacy_fwi_seismogram->sectionvzdata;
        shot_request.data_weight = data_weight;
        if (exact_sh_agc(LNORM)) shot_request.agc = request->agc;
        shot_request.ncc_scope = NKK_SCOPE;          /* SH-S4 */
        shot_request.ncc_floor = exact_sh_s4_floor();
        shot_request.windows = visco_sh_exact_windows();     /* SH-FENSTER-01 */
        if (visco_sh_exact_stf_active() && (LNORM == 2)) {
            head[1] = stf_phi;
        } else {
            /* SH-S4: with NCC or AGC the fixed signal B v of INV_STF 3 drives
             * the forward and the shot objective is the data misfit. */
            shot_status = visco_sh_exact_objective_shot(
                    &shot_request, &shot_result);
            if (shot_status == 0) head[1] = shot_result.objective;
            if (shot_status == 0)
                shot_status = visco_sh_exact_windows_record(request->acquisition,
                        ishot, nrec_local, nrec_global, request->ns,
                        request->legacy_fwi_seismogram->sectionvzdata);
        }
    }
    free(data_weight);
    data_weight = NULL;

    if (request->acquisition->signals != NULL) {
        free_matrix(request->acquisition->signals, 1, nsrc_local,
                    1, request->ns);
        request->acquisition->signals = NULL;
    }
    if (request->acquisition->srcpos_loc != NULL) {
        free_matrix(request->acquisition->srcpos_loc, 1, 8,
                    1, nsrc_local);
        request->acquisition->srcpos_loc = NULL;
    }
    if (READREC == 2)
        exact_objective_multi_release_dynamic_receivers(
                request, nrec_local, nrec_global);
    head[0] = (double)shot_status;
}

/* shot_objectives: NULL, or an array of result->shot_count values that takes
 * the objective of every shot in shot order (FWI-OBJECTIVE-ONLY-01). */
int visco_sh_exact_objective_shots(
        const struct visco_sh_exact_multi_shot_request *request,
        struct visco_sh_exact_multi_shot_result *result,
        double *shot_objectives) {
    extern int RUN_MULTIPLE_SHOTS, READREC;
    MPI_Comm group = denise_sh_group_comm();
    int nshots, first, g, groups, source_columns, shot_status;
    double head[2], *heads = NULL;
    double objective = 0.0;

    shot_status = (result == NULL) ? -1 : exact_objective_multi_preflight(request);
    groups = visco_sh_exact_group_count();
    /* SH-K8: the energy fields of this wrapper are running sums over the
     * shots; with several groups only the gradient wrapper forms them. */
    if ((shot_status == 0) && (groups > 1) &&
            ((request->source_energy != NULL) || (request->receiver_energy != NULL)))
        shot_status = -1;
    shot_status = exact_sh_collective_status(group,
            "objective request/receiver preflight", shot_status);
    if (shot_status != 0) return shot_status;
    nshots = RUN_MULTIPLE_SHOTS ? request->nsrc : 1;
    shot_status = exact_sh_check_schedule(nshots, READREC, request->ns);
    if (shot_status != 0) return shot_status;
    source_columns = RUN_MULTIPLE_SHOTS ? 1 : request->nsrc;
    heads = (double *)malloc((size_t)groups * 2 * sizeof(double));
    shot_status = exact_sh_collective_status(group, "shot-group buffers",
            heads == NULL ? -2 : 0);
    if (shot_status != 0) { free(heads); return shot_status; }

    /* SH-K8: rounds of G shots; shot objectives are added in shot order. */
    for (first = 1; first <= nshots; first += groups) {
        int ishot = first + visco_sh_exact_group_index();
        head[0] = 0.0; head[1] = 0.0;
        if (ishot <= nshots)
            exact_objective_multi_shot(request, ishot, nshots, source_columns, head);
        shot_status = visco_sh_exact_round_gather(head, 2, heads, NULL, 0, NULL);
        if (shot_status != 0) { free(heads); return shot_status; }
        for (g = 0; (g < groups) && (first + g <= nshots); ++g) {
            if (heads[2 * g] != 0.0) {
                shot_status = (int)heads[2 * g];
                free(heads);
                return shot_status;
            }
            objective += heads[2 * g + 1];
            if (shot_objectives != NULL)
                shot_objectives[first + g - 1] = heads[2 * g + 1];
        }
    }
    free(heads);

    result->objective = objective;
    result->shot_count = nshots;
    return 0;
}

int visco_sh_exact_objective(
        const struct visco_sh_exact_multi_shot_request *request,
        struct visco_sh_exact_multi_shot_result *result) {
    return visco_sh_exact_objective_shots(request, result, NULL);
}
