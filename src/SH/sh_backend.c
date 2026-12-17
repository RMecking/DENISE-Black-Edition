/* SH-CUDA-01: backend selection for the exact viscoelastic SH path
 * (docs/sh_cuda_01_contract.md).
 *
 * DENISE_SH_BACKEND = cpu (or unset): CPU, unchanged;  cuda: one CUDA device;
 * any other value: stop.  The plain denise is built without
 * DENISE_ENABLE_CUDA_SH and stops on cuda; denise_cuda builds this file with
 * it and runs the exact SH forward, reverse and material-gradient sums on the
 * device.  A requested CUDA path never falls back to the CPU. */

#include "fd.h"

#ifdef DENISE_ENABLE_CUDA_SH
#include "denise_cuda_sh.h"
#endif

static int sh_backend_state = 0;    /* 0 cpu, 1 cuda (after preflight) */

void denise_sh_backend_preflight_impl(void) {
    const char *selector = getenv("DENISE_SH_BACKEND");
    char message[STRING_SIZE2];

    sh_backend_state = 0;
    if ((selector == NULL) || (selector[0] == '\0') || (strcmp(selector, "cpu") == 0))
        return;
    if (strcmp(selector, "cuda") != 0) {
        snprintf(message, sizeof(message),
                 " Unknown DENISE_SH_BACKEND='%s' (allowed: cpu, cuda).", selector);
        err(message);
    }
#ifndef DENISE_ENABLE_CUDA_SH
    err(" DENISE_SH_BACKEND=cuda needs the denise_cuda program (make denise_cuda); "
        "this denise has no CUDA SH path and does not fall back to the CPU.");
#else
    {
        extern int MODE, L, NPROCX, NPROCY, BOUNDARY, FDORDER, SNAP, SEISMO, FW;
        extern int NX, NY, FREE_SURF;
        int world = 0;
        struct dsh_device_info info;

        MPI_Comm_size(MPI_COMM_WORLD, &world);
        if (!(((MODE == 0) || (MODE == 1)) && (L >= 1)))
            err(" DENISE_SH_BACKEND=cuda: only the exact viscoelastic SH FWI (MODE 1, L >= 1) "
                "and the viscoelastic SH forward (MODE 0, L >= 1) run on CUDA; the elastic "
                "SH path, SH-RTM and MODE 3 are CPU only.");
        if ((NPROCX * NPROCY != 1) || (world != 1)) {
            snprintf(message, sizeof(message),
                     " DENISE_SH_BACKEND=cuda needs exactly one process (NPROCX*NPROCY = %d, "
                     "processes = %d; shot groups are CPU only).", NPROCX * NPROCY, world);
            err(message);
        }
        if (BOUNDARY != 0) err(" DENISE_SH_BACKEND=cuda: BOUNDARY must be 0.");
        if ((FDORDER != 4) && (FDORDER != 8)) {
            snprintf(message, sizeof(message),
                     " DENISE_SH_BACKEND=cuda: FD_ORDER %d is not released (4 and 8 are).", FDORDER);
            err(message);
        }
        if (SNAP != 0) err(" DENISE_SH_BACKEND=cuda: snapshots (SNAP > 0) are CPU only.");
        if (SEISMO != 1) err(" DENISE_SH_BACKEND=cuda: SEISMO must be 1.");
        if (L > 64) err(" DENISE_SH_BACKEND=cuda: at most 64 relaxation mechanisms.");
        if ((FW > 0) && ((NX <= 2 * FW) || (!FREE_SURF && (NY <= 2 * FW))))
            err(" DENISE_SH_BACKEND=cuda: the CPML frames overlap.");
        if (getenv("DENISE_SH_EXACT_SEGMENTS_VERIFY") != NULL)
            err(" DENISE_SH_BACKEND=cuda: DENISE_SH_EXACT_SEGMENTS_VERIFY is a CPU check.");
        if (dsh_device_query(&info) != 0) {
            snprintf(message, sizeof(message), " DENISE_SH_BACKEND=cuda: device query failed: %s",
                     dsh_last_error());
            err(message);
        }
        if (info.count != 1) {
            snprintf(message, sizeof(message),
                     " DENISE_SH_BACKEND=cuda needs exactly one visible CUDA device (found %d).",
                     info.count);
            err(message);
        }
    }
    sh_backend_state = 1;
#endif
}

int denise_sh_backend_cuda_impl(void) {
    return sh_backend_state == 1;
}

#ifndef DENISE_ENABLE_CUDA_SH

void denise_sh_cuda_history_plan(int ntr, int nsrc) {
    (void)ntr; (void)nsrc;
    err(" CUDA SH history plan requested in a denise without CUDA SH.");
}

void denise_sh_cuda_forward(struct waveSH *waveSH, struct waveSH_PML *waveSH_PML,
        struct matSH *matSH, struct seisSH *seisSH, struct acq *acq, float *hc,
        int ishot, int nshots, int nsrc_loc, int ntr, float **Ws, int *DTINV_help,
        int mode, int keep_history) {
    (void)waveSH; (void)waveSH_PML; (void)matSH; (void)seisSH; (void)acq; (void)hc;
    (void)ishot; (void)nshots; (void)nsrc_loc; (void)ntr; (void)Ws; (void)DTINV_help;
    (void)mode; (void)keep_history;
    err(" CUDA SH forward requested in a denise without CUDA SH.");
}

int denise_sh_cuda_gradient_reverse(const struct visco_sh_full_step_config *cfg,
        const double *bar_receiver,
        const struct visco_sh_reverse_time_material_context *material) {
    (void)cfg; (void)bar_receiver; (void)material;
    return -1;
}

#else  /* DENISE_ENABLE_CUDA_SH */

static struct dsh_dims cur_dims;
static struct dsh_plan cur_plan;
static int context_ready = 0, plan_ready = 0;

static size_t record_bytes(void) {
    extern int NX, NY;
    return (size_t)3 * NX * NY * sizeof(float);
}

static size_t checkpoint_bytes(void) {
    extern int NX, NY, FDORDER, FW, L;
    size_t h = FDORDER / 2, field = ((size_t)NY + 2 * h + 2) * ((size_t)NX + 2 * h + 2);
    return (3 * field + 2 * field * (size_t)L + 4 * (size_t)FW * ((size_t)NX + NY)) * sizeof(float);
}

static struct dsh_plan plan_a(int segments) {
    extern int NT;
    struct dsh_plan p;
    memset(&p, 0, sizeof(p));
    p.kind = 1;
    if (segments < 1) segments = 1;
    if (segments > NT) segments = NT;
    p.seg_len = (NT + segments - 1) / segments;
    p.segments = (NT + p.seg_len - 1) / p.seg_len;
    return p;
}

/* two levels: the outer count with the smallest history (ties: fewer outer
 * checkpoints), the inner count by the one-level rule inside an outer
 * segment */
static struct dsh_plan plan_b(void) {
    extern int NT;
    struct dsh_plan best, p;
    double c = (double)checkpoint_bytes(), r = (double)record_bytes(), mem, best_mem = -1.0;
    int s1, s2, l1, l2, s1e, s2e;
    memset(&best, 0, sizeof(best));
    for (s1 = 1; s1 <= NT && s1 <= 4096; ++s1) {
        l1 = (NT + s1 - 1) / s1;
        s1e = (NT + l1 - 1) / l1;
        s2 = (int)floor(sqrt((double)l1 * r / c) + 0.5);
        if (s2 < 1) s2 = 1;
        if (s2 > l1) s2 = l1;
        l2 = (l1 + s2 - 1) / s2;
        s2e = (l1 + l2 - 1) / l2;
        mem = ((double)(s1e - 1) + (double)(s2e - 1)) * c + (double)l2 * r;
        if ((best_mem < 0.0) || (mem < best_mem)) {
            memset(&p, 0, sizeof(p));
            p.kind = 2; p.segments = s1e; p.seg_len = l1;
            p.inner_segments = s2e; p.inner_len = l2;
            best = p;
            best_mem = mem;
        }
    }
    return best;
}

static struct dsh_plan plan_forward_only(void) {
    struct dsh_plan p;
    memset(&p, 0, sizeof(p));
    p.kind = 3;
    return p;
}

static void fill_dims(struct dsh_dims *d, int ntr, int nsrc) {
    extern int NX, NY, FDORDER, L, FW, FREE_SURF, NT;
    memset(d, 0, sizeof(*d));
    d->nx = NX; d->ny = NY; d->h = FDORDER / 2; d->mechanisms = L; d->fw = FW;
    d->free_surface = FREE_SURF; d->nt = NT; d->nrec = ntr; d->nsrc = nsrc;
}

static const char *plan_name(int kind) {
    switch (kind) {
    case 0: return "full_storage";
    case 1: return "A_one_level";
    case 2: return "B_two_levels";
    default: return "forward_only";
    }
}

static void create_context(const struct dsh_dims *d, const struct dsh_plan *p, int report) {
    extern int MYID;
    struct dsh_device_info info;
    char message[512];
    double gib = 1073741824.0, need, reserve;
    size_t need_b;

    if (context_ready) dsh_destroy();
    context_ready = 0;
    if (dsh_device_query(&info) != 0) {
        snprintf(message, sizeof(message), " CUDA SH device query failed: %s", dsh_last_error());
        err(message);
    }
    need_b = dsh_bytes_needed(d, p);
    need = (double)need_b;
    reserve = 0.10 * (double)info.total_bytes;
    if (reserve < 0.5 * gib) reserve = 0.5 * gib;
    if (report && (MYID == 0)) {
        printf("Exact SH history CUDA: device %s cc %d.%d total_GiB %.3f free_GiB %.3f plan %s "
               "segments %d seg_len %d inner_segments %d inner_len %d checkpoints %d "
               "need_GiB %.3f reserve_GiB %.3f\n",
               info.name, info.cc_major, info.cc_minor, info.total_bytes / gib,
               info.free_bytes / gib, plan_name(p->kind), p->segments, p->seg_len,
               p->inner_segments, p->inner_len,
               (p->kind == 1 || p->kind == 2) ? (p->segments - 1) +
                   (p->kind == 2 ? p->inner_segments - 1 : 0) : 0,
               need / gib, reserve / gib);
        fflush(stdout);
    }
    if (need + reserve > (double)info.free_bytes) {
        snprintf(message, sizeof(message),
                 " CUDA SH memory plan %s needs %.2f GiB plus reserve %.2f GiB, but only %.2f GiB "
                 "are free on %s.%s", plan_name(p->kind), need / gib, reserve / gib,
                 info.free_bytes / gib, info.name,
                 (p->kind == 0 || p->kind == 1) ?
                 " Set SH_EXACT_SEGMENTS (parameter record 135) to -1 for the automatic plan." : "");
        err(message);
    }
    if (dsh_create(d, p) != 0) {
        snprintf(message, sizeof(message), " CUDA SH allocation failed: %s", dsh_last_error());
        err(message);
    }
    cur_dims = *d;
    cur_plan = *p;
    context_ready = 1;
}

static int fits(const struct dsh_dims *d, const struct dsh_plan *p) {
    struct dsh_device_info info;
    double reserve;
    if (dsh_device_query(&info) != 0) return 0;
    reserve = 0.10 * (double)info.total_bytes;
    if (reserve < 0.5 * 1073741824.0) reserve = 0.5 * 1073741824.0;
    return (double)dsh_bytes_needed(d, p) + reserve <= (double)info.free_bytes;
}

/* FWI: memory plan before iteration 1 (record 135 SH_EXACT_SEGMENTS and
 * DENISE_SH_CUDA_LEVELS), creating the device context */
void denise_sh_cuda_history_plan(int ntr, int nsrc) {
    extern int SH_EXACT_SEGMENTS;
    const char *levels_env = getenv("DENISE_SH_CUDA_LEVELS");
    int levels = 0;
    struct dsh_dims d;
    struct dsh_plan p;

    if (levels_env != NULL && levels_env[0] != '\0') {
        if (strcmp(levels_env, "1") == 0) levels = 1;
        else if (strcmp(levels_env, "2") == 0) levels = 2;
        else err(" DENISE_SH_CUDA_LEVELS must be 1 or 2.");
    }
    if (SH_EXACT_SEGMENTS < -1)
        err(" Exact viscoelastic SH FWI: SH_EXACT_SEGMENTS (parameter record 135) must be "
            "0 (full storage), -1 (automatic checkpoint/replay) or a segment count > 0.");
    if ((SH_EXACT_SEGMENTS >= 0) && (levels != 0))
        err(" DENISE_SH_CUDA_LEVELS applies only to SH_EXACT_SEGMENTS = -1.");
    fill_dims(&d, ntr, nsrc);
    if (SH_EXACT_SEGMENTS == 0) {
        memset(&p, 0, sizeof(p));
        p.kind = 0;
    } else if (SH_EXACT_SEGMENTS > 0) {
        p = plan_a(sh_visc_exact_segments(SH_EXACT_SEGMENTS));
    } else if (levels == 1) {
        p = plan_a(sh_visc_exact_segments(-1));
    } else if (levels == 2) {
        p = plan_b();
    } else {
        p = plan_a(sh_visc_exact_segments(-1));
        if (!fits(&d, &p)) p = plan_b();
    }
    create_context(&d, &p, 1);
    plan_ready = 1;
}

static float *owned_buffer(size_t count) {
    float *b = (float *)malloc(count * sizeof(float));
    if (b == NULL) err(" CUDA SH: host buffer allocation failed.");
    return b;
}

void denise_sh_cuda_forward(struct waveSH *waveSH, struct waveSH_PML *waveSH_PML,
        struct matSH *matSH, struct seisSH *seisSH, struct acq *acq, float *hc,
        int ishot, int nshots, int nsrc_loc, int ntr, float **Ws, int *DTINV_help,
        int mode, int keep_history) {
    extern float DT, DH;
    extern int NX, NY, NT, L, FW, FDORDER, MYID, MODE, INV_STF, ADJ_SIGN;
    extern FILE *FP;
    struct dsh_dims d;
    struct dsh_forward_inputs in;
    struct dsh_host_state fin;
    float hcl[DSH_MAX_HALF_ORDER + 1], dhi, dthalbe;
    float *mat, *signals, *traces, *probe, *energy = NULL, *prof[12];
    int *geo, h = FDORDER / 2, nd = FDORDER / 2 + 1, i, j, l, k, n;
    size_t N = (size_t)NX * NY, fw2 = (size_t)(2 * FW > 0 ? 2 * FW : 1);
    char message[STRING_SIZE2];

    if ((mode != 0) && (mode != 2)) err(" CUDA SH forward: only modes 0 and 2.");
    if (keep_history && !plan_ready) err(" CUDA SH forward: no history plan.");
    if (MYID == 0) {
        if ((INV_STF == 0) && (mode == 0)) {
            fprintf(FP, "\n==================================================================================\n");
            fprintf(FP, "\n *****  Starting simulation (forward model) for shot %d of %d  ********** \n", ishot, nshots);
            fprintf(FP, "\n==================================================================================\n\n");
        }
        if ((INV_STF == 1) && (mode == 0)) {
            fprintf(FP, "\n==================================================================================\n");
            fprintf(FP, "\n *****  Starting simulation (STF) for shot %d of %d  ********** \n", ishot, nshots);
            fprintf(FP, "\n==================================================================================\n\n");
        }
    }
    ADJ_SIGN = 1;   /* as the CPU forward for modes 0 and 2 */

    fill_dims(&d, ntr, nsrc_loc);
    /* MODE 0: a forward-only context, reported once; FWI: the plan of
     * denise_sh_cuda_history_plan, re-created when the shot geometry sizes
     * change */
    if (!context_ready || (d.nrec != cur_dims.nrec) || (d.nsrc != cur_dims.nsrc)) {
        struct dsh_plan p = plan_ready ? cur_plan : plan_forward_only();
        create_context(&d, &p, !context_ready && !plan_ready);
    }

    /* packed inputs */
    memset(&in, 0, sizeof(in));
    dhi = 1.0 / DH;          /* as update_s_visc_PML_SH */
    dthalbe = DT / 2.0;
    in.dt = DT; in.dh = DH; in.dhi = dhi; in.dthalbe = dthalbe;
    hcl[0] = 0.0f;
    for (k = 1; k <= h; ++k) hcl[k] = hc[k];
    in.hc = hcl;
    mat = owned_buffer(3 * N + 2 * N * (size_t)L + 4 * (size_t)L);
    for (j = 1; j <= NY; ++j)
        for (i = 1; i <= NX; ++i) {
            size_t w = (size_t)(j - 1) * NX + (i - 1);
            mat[w] = matSH->prhoi[j][i];
            mat[N + w] = matSH->fipjp[j][i];
            mat[2 * N + w] = matSH->f[j][i];
            for (l = 1; l <= L; ++l) {
                mat[3 * N + w * L + (l - 1)] = matSH->dip[j][i][l];
                mat[3 * N + N * L + w * L + (l - 1)] = matSH->d[j][i][l];
            }
        }
    for (l = 1; l <= L; ++l) {
        mat[3 * N + 2 * N * L + (l - 1)] = matSH->bip[l];
        mat[3 * N + 2 * N * L + L + (l - 1)] = matSH->bjm[l];
        mat[3 * N + 2 * N * L + 2 * L + (l - 1)] = matSH->cip[l];
        mat[3 * N + 2 * N * L + 3 * L + (l - 1)] = matSH->cjm[l];
    }
    in.rhoi = mat; in.fipjp = mat + N; in.f = mat + 2 * N;
    in.dip = mat + 3 * N; in.d = mat + 3 * N + N * L;
    in.bip = mat + 3 * N + 2 * N * L; in.bjm = in.bip + L;
    in.cip = in.bip + 2 * L; in.cjm = in.bip + 3 * L;
    {
        float *src[12] = {waveSH_PML->K_x, waveSH_PML->a_x, waveSH_PML->b_x,
                          waveSH_PML->K_x_half, waveSH_PML->a_x_half, waveSH_PML->b_x_half,
                          waveSH_PML->K_y, waveSH_PML->a_y, waveSH_PML->b_y,
                          waveSH_PML->K_y_half, waveSH_PML->a_y_half, waveSH_PML->b_y_half};
        for (k = 0; k < 12; ++k) {
            prof[k] = owned_buffer(fw2);
            for (i = 0; i < (int)fw2; ++i) prof[k][i] = (FW > 0) ? src[k][i + 1] : 0.0f;
        }
        in.K_x = prof[0]; in.a_x = prof[1]; in.b_x = prof[2];
        in.K_x_half = prof[3]; in.a_x_half = prof[4]; in.b_x_half = prof[5];
        in.K_y = prof[6]; in.a_y = prof[7]; in.b_y = prof[8];
        in.K_y_half = prof[9]; in.a_y_half = prof[10]; in.b_y_half = prof[11];
    }
    geo = (int *)malloc((3 * (size_t)nsrc_loc + 2 * (size_t)ntr + 1) * sizeof(int));
    signals = owned_buffer((size_t)nsrc_loc * NT + 1);
    if (geo == NULL) err(" CUDA SH: host buffer allocation failed.");
    for (l = 1; l <= nsrc_loc; ++l) {
        geo[l - 1] = (int)acq->srcpos_loc[1][l];
        geo[nsrc_loc + l - 1] = (int)acq->srcpos_loc[2][l];
        geo[2 * nsrc_loc + l - 1] = (int)acq->srcpos_loc[8][l];
        for (n = 1; n <= NT; ++n) signals[(size_t)(l - 1) * NT + (n - 1)] = acq->signals[l][n];
    }
    for (k = 1; k <= ntr; ++k) {
        geo[3 * nsrc_loc + k - 1] = acq->recpos_loc[1][k];
        geo[3 * nsrc_loc + ntr + k - 1] = acq->recpos_loc[2][k];
    }
    in.src_x = geo; in.src_y = geo + nsrc_loc; in.src_type = geo + 2 * nsrc_loc;
    in.signals = signals;
    in.rec_x = geo + 3 * nsrc_loc; in.rec_y = geo + 3 * nsrc_loc + ntr;
    {   /* SH-TOPO-FS-01 stage 3b: staircase lists (dsh_create drops them) */
        extern int SH_TOPO_FS;
        struct dsh_topo topo;
        if (SH_TOPO_FS) {
            sh_topo_fs_check_points(acq->srcpos_loc, nsrc_loc, acq->recpos_loc, ntr);
            if (!sh_topo_fs_lists(&topo)) err(" CUDA SH: staircase lists missing.");
        }
        if (dsh_upload_topo(SH_TOPO_FS ? &topo : NULL) != 0) {
            snprintf(message, sizeof(message), " CUDA SH staircase upload failed: %s", dsh_last_error());
            err(message);
        }
    }
    if (dsh_upload_forward(&in) != 0) {
        snprintf(message, sizeof(message), " CUDA SH upload failed: %s", dsh_last_error());
        err(message);
    }

    traces = owned_buffer((size_t)ntr * NT + 1);
    probe = owned_buffer((size_t)NT);
    if (keep_history && (Ws != NULL)) {
        energy = owned_buffer(N);
        for (j = 1; j <= NY; ++j)
            for (i = 1; i <= NX; ++i) energy[(size_t)(j - 1) * NX + (i - 1)] = Ws[j][i];
    }
    fin.vz = &waveSH->pvz[-nd + 1][-nd + 1];
    fin.sxz = &waveSH->psxz[-nd + 1][-nd + 1];
    fin.syz = &waveSH->psyz[-nd + 1][-nd + 1];
    fin.r = &waveSH->pr[-nd + 1][-nd + 1][1];
    fin.q = &waveSH->pq[-nd + 1][-nd + 1][1];
    fin.psi_sxz_x = (FW > 0) ? &waveSH_PML->psi_sxz_x[1][1] : NULL;
    fin.psi_vzx = (FW > 0) ? &waveSH_PML->psi_vzx[1][1] : NULL;
    fin.psi_syz_y = (FW > 0) ? &waveSH_PML->psi_syz_y[1][1] : NULL;
    fin.psi_vzy = (FW > 0) ? &waveSH_PML->psi_vzy[1][1] : NULL;
    if (dsh_forward(keep_history, energy, traces, probe, &fin) != 0) {
        snprintf(message, sizeof(message), " CUDA SH forward failed: %s", dsh_last_error());
        err(message);
    }
    /* the CPU checks vz[NY/2][NX/2] at the start of every step */
    for (n = 1; n < NT; ++n)
        if (isnan(probe[n - 1])) {
            fprintf(FP, "\n Time step: %d; pvy: %f \n", n + 1, probe[n - 1]);
            err(" Simulation is unstable !");
        }
    for (k = 1; k <= ntr; ++k)
        for (n = 1; n <= NT; ++n)
            seisSH->sectionvz[k][n] = traces[(size_t)(k - 1) * NT + (n - 1)];
    if (energy != NULL) {
        for (j = 1; j <= NY; ++j)
            for (i = 1; i <= NX; ++i) Ws[j][i] = energy[(size_t)(j - 1) * NX + (i - 1)];
        free(energy);
    }
    if ((mode == 0) && ((MODE == 1) || (MODE == 2)) && (DTINV_help != NULL))
        for (n = 1; n <= NT; ++n) DTINV_help[n] = 1;
    for (k = 0; k < 12; ++k) free(prof[k]);
    free(mat); free(geo); free(signals); free(traces); free(probe);
}

int denise_sh_cuda_gradient_reverse(const struct visco_sh_full_step_config *cfg,
        const double *bar_receiver,
        const struct visco_sh_reverse_time_material_context *material) {
    extern int NT;
    struct visco_sh_material_adjoint_step_context step_material;
    struct visco_sh_reverse_material_plan *plan = NULL;
    struct dsh_reverse_inputs in;
    struct visco_sh_native_material_gradient_fields native;
    double *sums[5], **rows[5], *ax, *ay, *axd;
    int *axi, *cells, nc = 0, k, m, j, status = 0, flags = 0, stride = 0;
    int nx = cfg->nx, ny = cfg->ny, L = cfg->mechanisms, h = cfg->fdorder / 2;
    size_t N = (size_t)nx * ny, A = (size_t)(nx > ny ? nx : ny) + 1;
    struct dsh_timing t0, t1;

    if (!context_ready || !plan_ready) return -1;
    memset(&in, 0, sizeof(in));
    memset(&step_material, 0, sizeof(step_material));
    step_material.mu_x = material->mu_x; step_material.tau_x = material->tau_x;
    step_material.mu_y = material->mu_y; step_material.tau_y = material->tau_y;
    step_material.reference_sum = material->reference_sum;
    step_material.eta_x = material->eta_x; step_material.eta_y = material->eta_y;
    status = visco_sh_reverse_material_plan_create(cfg, &step_material, &plan);
    if (status != 0) return status;
    in.coef = visco_sh_reverse_material_plan_coefficients(plan, &stride);
    if ((in.coef == NULL) || (stride != 4 + 4 * L)) {
        visco_sh_reverse_material_plan_free(plan);
        return -1;
    }
    ax = (double *)malloc(2 * (size_t)L * sizeof(double));
    axi = (int *)calloc(8 * A, sizeof(int));
    axd = (double *)calloc(12 * A, sizeof(double));
    cells = (int *)malloc((4 * (size_t)cfg->nrec + 8) * sizeof(int));
    for (k = 0; k < 5; ++k) {
        sums[k] = (double *)malloc(N * sizeof(double));
        rows[k] = (double **)malloc(((size_t)ny + 2) * sizeof(double *));
    }
    if ((ax == NULL) || (axi == NULL) || (axd == NULL) || (cells == NULL)) status = -1;
    for (k = 0; k < 5; ++k) if ((sums[k] == NULL) || (rows[k] == NULL)) status = -1;
    if (status != 0) goto cleanup;
    ay = ax + L;
    for (k = 0; k < L; ++k) {
        ax[k] = (double)cfg->bip[k + 1] * cfg->cip[k + 1];
        ay[k] = (double)cfg->bjm[k + 1] * cfg->cjm[k + 1];
    }
    in.ax = ax; in.ay = ay;
    /* CPML selections, with the selector functions of the CPU reverse step */
    for (k = 1; (status == 0) && (k <= nx); ++k) {
        status = visco_sh_stress_cpml_select_x(k, nx, cfg->fw, cfg->boundary, cfg->pos[1],
                cfg->nproc_x, cfg->K_x_half, cfg->a_x_half, cfg->b_x_half,
                &axi[k], &axi[A + k], &axd[k], &axd[A + k], &axd[2 * A + k]);
        if (status == 0)
            status = visco_sh_velocity_cpml_select_x(k, nx, cfg->fw, cfg->boundary, cfg->pos[1],
                    cfg->nproc_x, cfg->K_x, cfg->a_x, cfg->b_x,
                    &axi[4 * A + k], &axi[5 * A + k], &axd[6 * A + k], &axd[7 * A + k],
                    &axd[8 * A + k]);
    }
    for (k = 1; (status == 0) && (k <= ny); ++k) {
        status = visco_sh_stress_cpml_select_y(k, ny, cfg->fw, cfg->free_surface, cfg->pos[2],
                cfg->nproc_y, cfg->K_y, cfg->a_y, cfg->b_y, cfg->K_y_half, cfg->a_y_half,
                cfg->b_y_half, &axi[2 * A + k], &axi[3 * A + k], &axd[3 * A + k],
                &axd[4 * A + k], &axd[5 * A + k]);
        if (status == 0)
            status = visco_sh_velocity_cpml_select_y(k, ny, cfg->fw, cfg->free_surface,
                    cfg->pos[2], cfg->nproc_y, cfg->K_y, cfg->a_y, cfg->b_y,
                    &axi[6 * A + k], &axi[7 * A + k], &axd[9 * A + k], &axd[10 * A + k],
                    &axd[11 * A + k]);
    }
    if (status != 0) goto cleanup;
    in.s_x_active = axi; in.s_x_aux = axi + A; in.s_y_active = axi + 2 * A; in.s_y_aux = axi + 3 * A;
    in.v_x_active = axi + 4 * A; in.v_x_aux = axi + 5 * A;
    in.v_y_active = axi + 6 * A; in.v_y_aux = axi + 7 * A;
    in.s_x_K = axd; in.s_x_a = axd + A; in.s_x_b = axd + 2 * A;
    in.s_y_K = axd + 3 * A; in.s_y_a = axd + 4 * A; in.s_y_b = axd + 5 * A;
    in.v_x_K = axd + 6 * A; in.v_x_a = axd + 7 * A; in.v_x_b = axd + 8 * A;
    in.v_y_K = axd + 9 * A; in.v_y_a = axd + 10 * A; in.v_y_b = axd + 11 * A;
    /* receiver cells: range check of receiver_transpose, groups in receiver order */
    {
        int *cx = cells, *cy, *start, *group, ng = 0, nrec = cfg->nrec;
        for (k = 0; k < nrec; ++k)
            if ((cfg->rec_x[k] < 1 - h) || (cfg->rec_x[k] > nx + h) ||
                    (cfg->rec_y[k] < -h) || (cfg->rec_y[k] > ny + h + 1)) status = -1;
        if (status != 0) goto cleanup;
        for (k = 0; k < nrec; ++k) {
            for (m = 0; m < k; ++m)
                if ((cfg->rec_x[m] == cfg->rec_x[k]) && (cfg->rec_y[m] == cfg->rec_y[k])) break;
            if (m == k) ++nc;
        }
        cy = cx + nc; start = cy + nc; group = start + nc + 1;
        nc = 0;
        for (k = 0; k < nrec; ++k) {
            for (m = 0; m < k; ++m)
                if ((cfg->rec_x[m] == cfg->rec_x[k]) && (cfg->rec_y[m] == cfg->rec_y[k])) break;
            if (m < k) continue;
            cx[nc] = cfg->rec_x[k];
            cy[nc] = cfg->rec_y[k];
            start[nc] = ng;
            for (m = k; m < nrec; ++m)
                if ((cfg->rec_x[m] == cfg->rec_x[k]) && (cfg->rec_y[m] == cfg->rec_y[k]))
                    group[ng++] = m;
            ++nc;
        }
        start[nc] = ng;
        in.ncells = nc; in.cell_x = cx; in.cell_y = cy; in.group_start = start; in.group = group;
    }
    in.bar_receiver = bar_receiver;
    dsh_get_timing(&t0);
    if (dsh_reverse(&in, sums, &flags) != 0) {
        fprintf(stderr, "CUDA SH reverse failed: %s\n", dsh_last_error());
        status = -1;
        goto cleanup;
    }
    dsh_get_timing(&t1);
    if (flags != 0) {
        fprintf(stderr, "CUDA SH reverse: value check failed (flags 0x%x)\n", flags);
        status = -1;
        goto cleanup;
    }
    {
        extern int MYID;
        if ((MYID == 0) && (getenv("DENISE_SH_CUDA_TIMING") != NULL))
            printf("Exact SH history CUDA timing: forward_ms %.1f replay_ms %.1f reverse_ms %.1f "
                   "replay_steps %lld reverse_steps %lld\n",
                   t1.forward_ms, t1.replay_ms - t0.replay_ms, t1.reverse_ms - t0.reverse_ms,
                   t1.replay_steps - t0.replay_steps, t1.reverse_steps - t0.reverse_steps);
    }
    for (k = 0; k < 5; ++k)
        for (j = 1; j <= ny; ++j) rows[k][j] = sums[k] + (size_t)(j - 1) * nx - 1;
    native.g_rhoi = rows[0]; native.g_mu_x = rows[1]; native.g_mu_y = rows[2];
    native.g_tau_x = rows[3]; native.g_tau_y = rows[4];
    status = visco_sh_reverse_time_material_from_sums(cfg, NT, material, &native);

cleanup:
    visco_sh_reverse_material_plan_free(plan);
    free(ax); free(axi); free(axd); free(cells);
    for (k = 0; k < 5; ++k) { free(sums[k]); free(rows[k]); }
    return status;
}

#endif
