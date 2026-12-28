/* Inactive exact viscoelastic SH multi-shot objective/raw-gradient wrapper. */

#include "fd.h"
#include "exact_sh_receivers.h"
#include "exact_sh_data_ops.h"
#include "exact_sh_misfit.h"

static int exact_multi_preflight(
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
            (request->grad_primary == NULL) ||
            (request->grad_rho == NULL) || (request->grad_q == NULL) ||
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

static void exact_multi_zero_owned(float **field) {
    extern int NX, NY;
    int i, j;
    for (j = 1; j <= NY; ++j)
        for (i = 1; i <= NX; ++i) field[j][i] = 0.0f;
}

static void exact_multi_map_observed(
        struct seisSHfwi *seis, const struct acq *acquisition,
        int nrec_local, int ns) {
    int i, n;
    for (i = 1; i <= nrec_local; ++i)
        for (n = 1; n <= ns; ++n)
            seis->sectionvzdata[i][n] =
                seis->sectionread[acquisition->recpos_loc[3][i]][n];
}

static void exact_multi_release_dynamic_receivers(
        struct visco_sh_exact_multi_shot_request const *request,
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

/* One shot of the gradient wrapper on this process's group: receivers
 * (READREC = 2), source, data operators or SH-S3 estimation, exact shot
 * objective/gradient into the shot fields.  head[0] status, head[1] shot
 * objective, head[2]/head[3] SH-S3 D_forward/D_estimator.  Collective on the
 * group communicator; frees every per-shot allocation. */
static void exact_multi_gradient_shot(
        const struct visco_sh_exact_multi_shot_request *request, int ishot,
        int nshots, int source_columns, float **shot_primary,
        float **shot_rho, float **shot_q, float **shot_source_energy,
        float **shot_receiver_energy, double head[4]) {
    extern int RUN_MULTIPLE_SHOTS, READREC, QUELLTYP, QUELLART;
    extern int ORDER_SPIKE, LNORM, NKK_SCOPE;
    extern float FC_SPIKE_1, FC_SPIKE_2;
    extern FILE *FP;
    struct visco_sh_exact_shot_request shot_request;
    struct visco_sh_exact_shot_result shot_result;
    MPI_Comm group = denise_sh_group_comm();
    int nsrc_local, nrec_local, nrec_global, nt, shot_status;
    double stf_phi = 0.0;
    double *data_weight = NULL;

    head[0] = 0.0; head[1] = 0.0; head[2] = 0.0; head[3] = 0.0;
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
            exact_multi_release_dynamic_receivers(request, nrec_local, nrec_global);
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
        head[0] = (double)exact_sh_abort_phase(group, "gradient shot barrier", -2);
        return;
    }
    if (visco_sh_exact_stf_active()) {
        /* SH-S3: estimated source B v, B d, weights, shot objective. */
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
            "objective-gradient SH-S2 data operators", shot_status);
    }
    if (shot_status == 0) {
        exact_multi_map_observed(request->legacy_fwi_seismogram,
                                 request->acquisition, nrec_local, request->ns);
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
        /* SH-K8: energy of this shot only; the wrapper adds it in shot order. */
        shot_request.source_energy = shot_source_energy;
        shot_request.receiver_energy = shot_receiver_energy;
        shot_request.request_send = request->request_send;
        shot_request.request_receive = request->request_receive;
        shot_request.observed_vz =
            request->legacy_fwi_seismogram->sectionvzdata;
        shot_request.grad_primary = shot_primary;
        shot_request.grad_rho = shot_rho;
        shot_request.grad_q = shot_q;
        shot_request.data_weight = data_weight;
        if (exact_sh_agc(LNORM)) shot_request.agc = request->agc;
        shot_request.ncc_scope = NKK_SCOPE;          /* SH-S4 */
        shot_request.ncc_floor = exact_sh_s4_floor();
        shot_request.windows = visco_sh_exact_windows();     /* SH-FENSTER-01 */
        shot_status = visco_sh_exact_objective_gradient_shot(
                &shot_request, &shot_result);
        if (shot_status == 0) {
            if (visco_sh_exact_stf_active() && (LNORM == 2)) {
                /* SH-S3: Phi_s = D(v) + eps/2 |v|^2 from the estimator; the
                 * adjoint above used the forward of B v with the same
                 * weights.  The runtime cross-check of s = g * v (review
                 * V-7.5) is printed by the wrapper in shot order. */
                head[1] = stf_phi;
                head[2] = shot_result.objective;
                head[3] = visco_sh_exact_stf_shot_data_term();
            } else {
                /* SH-S4: with NCC or AGC (INV_STF 0 or 3) the shot objective is
                 * the data misfit of the forward of the fixed source. */
                head[1] = shot_result.objective;
            }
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
        exact_multi_release_dynamic_receivers(
                request, nrec_local, nrec_global);
    head[0] = (double)shot_status;
}

static void exact_multi_pack_owned(float *dst, float **field) {
    extern int NX, NY;
    int i, j;
    for (j = 1; j <= NY; ++j)
        for (i = 1; i <= NX; ++i) *dst++ = field[j][i];
}

static void exact_multi_add_packed(float **total, const float *src) {
    extern int NX, NY;
    int i, j;
    for (j = 1; j <= NY; ++j)
        for (i = 1; i <= NX; ++i) total[j][i] += *src++;
}

int visco_sh_exact_objective_gradient(
        const struct visco_sh_exact_multi_shot_request *request,
        struct visco_sh_exact_multi_shot_result *result) {
    extern int RUN_MULTIPLE_SHOTS, READREC, NX, NY, MYID, LNORM;
    MPI_Comm group = denise_sh_group_comm();
    float **shot_primary = NULL, **shot_rho = NULL, **shot_q = NULL;
    float **shot_source_energy = NULL, **shot_receiver_energy = NULL;
    float **totals[5], **parts[5];
    float *pack = NULL, *all_packs = NULL;
    double head[4], *heads = NULL;
    int nshots, first, g, k, groups, nfields, owned, source_columns;
    int shot_status, status = -1;
    double objective = 0.0;

    shot_status = (result == NULL) ? -1 : exact_multi_preflight(request);
    shot_status = exact_sh_collective_status(group,
            "objective-gradient request/receiver preflight", shot_status);
    if (shot_status != 0) return shot_status;
    nshots = RUN_MULTIPLE_SHOTS ? request->nsrc : 1;
    shot_status = exact_sh_check_schedule(nshots, READREC, request->ns);
    if (shot_status != 0) return shot_status;
    source_columns = RUN_MULTIPLE_SHOTS ? 1 : request->nsrc;
    groups = visco_sh_exact_group_count();
    owned = NX * NY;
    shot_primary = matrix(0, NY + 1, 0, NX + 1);
    shot_rho = matrix(0, NY + 1, 0, NX + 1);
    shot_q = matrix(0, NY + 1, 0, NX + 1);
    totals[0] = request->grad_primary; parts[0] = shot_primary;
    totals[1] = request->grad_rho;     parts[1] = shot_rho;
    totals[2] = request->grad_q;       parts[2] = shot_q;
    nfields = 3;
    if (request->source_energy != NULL) {
        shot_source_energy = matrix(0, NY + 1, 0, NX + 1);
        totals[nfields] = request->source_energy;
        parts[nfields++] = shot_source_energy;
    }
    if (request->receiver_energy != NULL) {
        shot_receiver_energy = matrix(0, NY + 1, 0, NX + 1);
        totals[nfields] = request->receiver_energy;
        parts[nfields++] = shot_receiver_energy;
    }
    pack = (float *)malloc((size_t)nfields * owned * sizeof(float));
    all_packs = (float *)malloc((size_t)groups * nfields * owned * sizeof(float));
    heads = (double *)malloc((size_t)groups * 4 * sizeof(double));
    status = exact_sh_collective_status(group, "shot-group buffers",
            ((pack == NULL) || (all_packs == NULL) || (heads == NULL)) ? -2 : 0);
    if (status != 0) goto cleanup;
    status = -1;
    exact_multi_zero_owned(request->grad_primary);
    exact_multi_zero_owned(request->grad_rho);
    exact_multi_zero_owned(request->grad_q);

    /* SH-K8: rounds of G shots; the contributions of a round are gathered
     * over the groups and added in shot order (bitwise independent of G). */
    for (first = 1; first <= nshots; first += groups) {
        int ishot = first + visco_sh_exact_group_index();
        head[0] = 0.0; head[1] = 0.0; head[2] = 0.0; head[3] = 0.0;
        memset(pack, 0, (size_t)nfields * owned * sizeof(float));
        if (ishot <= nshots) {
            for (k = 0; k < nfields; ++k) exact_multi_zero_owned(parts[k]);
            exact_multi_gradient_shot(request, ishot, nshots, source_columns,
                    shot_primary, shot_rho, shot_q, shot_source_energy,
                    shot_receiver_energy, head);
            if (head[0] == 0.0)
                for (k = 0; k < nfields; ++k)
                    exact_multi_pack_owned(pack + (size_t)k * owned, parts[k]);
        }
        shot_status = visco_sh_exact_round_gather(head, 4, heads, pack,
                nfields * owned, all_packs);
        if (shot_status != 0) { status = shot_status; goto cleanup; }
        for (g = 0; (g < groups) && (first + g <= nshots); ++g) {
            const double *h = heads + (size_t)g * 4;
            const float *src = all_packs + (size_t)g * nfields * owned;
            if (h[0] != 0.0) { status = (int)h[0]; goto cleanup; }
            objective += h[1];
            if (visco_sh_exact_stf_active() && (LNORM == 2) && (MYID == 0))
                printf("Exact SH STF: shot %d D_forward %e D_estimator %e rel %e\n",
                       first + g, h[2], h[3],
                       fabs(h[2] - h[3]) / (fabs(h[3]) > 0.0 ? fabs(h[3]) : 1.0));
            for (k = 0; k < nfields; ++k)
                exact_multi_add_packed(totals[k], src + (size_t)k * owned);
        }
    }
    result->objective = objective;
    result->shot_count = nshots;
    status = 0;

cleanup:
    free(heads);
    free(all_packs);
    free(pack);
    if (shot_receiver_energy != NULL)
        free_matrix(shot_receiver_energy, 0, NY + 1, 0, NX + 1);
    if (shot_source_energy != NULL)
        free_matrix(shot_source_energy, 0, NY + 1, 0, NX + 1);
    if (shot_q != NULL) free_matrix(shot_q, 0, NY + 1, 0, NX + 1);
    if (shot_rho != NULL) free_matrix(shot_rho, 0, NY + 1, 0, NX + 1);
    if (shot_primary != NULL) free_matrix(shot_primary, 0, NY + 1, 0, NX + 1);
    return status;
}
