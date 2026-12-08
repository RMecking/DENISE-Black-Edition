/* A-2 LSRTM: CUDA backend over FULL M9 migration contexts (J exists only
 * with full trajectory storage on CUDA). The CGLS loop is the shared one in
 * src/PSV/elastic_psv_lsrtm.c; no CUDA numerical kernel is changed. */
#include "denise_cuda_m9_lsrtm.h"
#include "denise_cuda_m9_elastic.h"
#include "denise_elastic_psv_image_conditioning.h"

#include <stdlib.h>
#include <string.h>

struct cuda_backend {
    const struct denise_elastic_psv_migration_request *request;
    struct denise_cuda_m9 *context;
    size_t cells;
    int shot;
    int epsilon_failed;
};

static size_t cuda_data_count(void *state, int shot) {
    struct cuda_backend *b = (struct cuda_backend *)state;
    return (size_t)b->request->nt * (size_t)b->request->shots[shot].receiver_count * 2u;
}

static int cuda_open(void *state, int shot, float *background) {
    struct cuda_backend *b = (struct cuda_backend *)state;
    const struct denise_elastic_psv_migration_request *q = b->request;
    const struct denise_elastic_psv_migration_shot *s = &q->shots[shot];
    struct denise_elastic_psv_born_config c;
    struct denise_cuda_m9_options options = {0, 0, 0};
    memset(&c, 0, sizeof(c));
    c.nx = q->nx; c.ny = q->ny; c.nt = q->nt; c.fw = q->fw; c.dh = q->dh; c.dt = q->dt;
    c.l = q->l; c.invmat1 = q->invmat1; c.fdorder = q->fdorder; c.ndt = q->ndt; c.dtinv = q->dtinv;
    c.free_surface = q->free_surface; c.boundary = q->boundary; c.mpi_size = q->mpi_size;
    c.receiver_components = q->receiver_components;
    c.lambda = q->lambda; c.mu = q->mu; c.rho = q->rho;
    c.source_i = s->source_i; c.source_j = s->source_j; c.source_samples = s->source_samples;
    c.receiver_count = s->receiver_count; c.receiver_i = s->receiver_i; c.receiver_j = s->receiver_j;
    c.cpml_enabled = q->cpml_enabled; c.pml_reflection = q->pml_reflection; c.pml_power = q->pml_power;
    c.pml_kmax = q->pml_kmax; c.pml_fpml = q->pml_fpml; c.pml_damping_speed = q->pml_damping_speed;
    b->epsilon_failed = 0;
    b->shot = shot;
    if (denise_cuda_m9_create_migration(&c, &options, &b->context) != 0) return -1;
    if (denise_cuda_m9_prepare(b->context) != 0) return -1;
    if (background && denise_cuda_m9_download(b->context, background, NULL, NULL, NULL) != 0) return -1;
    return 0;
}

static int cuda_apply_j(void *state, const float *dl, const float *dm, float *data) {
    struct cuda_backend *b = (struct cuda_backend *)state;
    if (denise_cuda_m9_apply_j(b->context, dl, dm, b->cells) != 0) return -1;
    return denise_cuda_m9_born_download(b->context, data, NULL, NULL, NULL, NULL);
}

static int cuda_apply_jt(void *state, const float *data, double *gl, double *gm) {
    struct cuda_backend *b = (struct cuda_backend *)state;
    size_t values = (size_t)b->request->nt * (size_t)b->request->shots[b->shot].receiver_count * 2u;
    if (denise_cuda_m9_apply_jt(b->context, data, values) != 0) return -1;
    return denise_cuda_m9_image_download(b->context, gl, gm, b->cells);
}

static int cuda_illuminate(void *state, double *w, double *wl, double *wm) {
    struct cuda_backend *b = (struct cuda_backend *)state;
    if (w && denise_cuda_m9_illumination(b->context, w, b->cells) != 0) return -1;
    if (wl && wm && denise_cuda_m9_illumination_classes(b->context, wl, wm, b->cells) != 0) return -1;
    return 0;
}

static int cuda_close(void *state) {
    struct cuda_backend *b = (struct cuda_backend *)state;
    return denise_cuda_m9_destroy(&b->context);
}

static int cuda_sum(void *state, double *values, int count) {
    (void)state; (void)values; (void)count;
    return 0;
}

static int cuda_epsilon(void *state, const double *w, double kappa, double *eps) {
    struct cuda_backend *b = (struct cuda_backend *)state;
    int status = denise_elastic_psv_illumination_epsilon(w, b->cells, kappa, eps);
    b->epsilon_failed = status != 0;
    return status;
}

static int cuda_offsets(void *state, int shot, double *offset) {
    struct cuda_backend *b = (struct cuda_backend *)state;
    return denise_elastic_psv_lsrtm_request_offsets(b->request, shot, offset);
}

static const char *cuda_error(void *state) {
    struct cuda_backend *b = (struct cuda_backend *)state;
    return b->epsilon_failed ? denise_elastic_psv_image_conditioning_last_error()
                             : denise_cuda_m9_last_error();
}

int denise_cuda_m9_lsrtm(
        const struct denise_elastic_psv_migration_request *q,
        const struct denise_elastic_psv_lsrtm_options *options,
        struct denise_elastic_psv_lsrtm_result *result) {
    struct cuda_backend state;
    struct denise_elastic_psv_lsrtm_backend backend;
    const float **data;
    int s, status;
    if (result) memset(result, 0, sizeof(*result));
    if (!q || q->shot_count < 1 || !q->shots || q->nx < 1 || q->ny < 1) return -1;
    memset(&state, 0, sizeof(state));
    state.request = q;
    state.cells = (size_t)q->nx * (size_t)q->ny;
    data = (const float **)malloc((size_t)q->shot_count * sizeof(*data));
    if (!data) return -1;
    for (s = 0; s < q->shot_count; ++s) data[s] = q->shots[s].migration_data;
    memset(&backend, 0, sizeof(backend));
    backend.state = &state; backend.cells = state.cells; backend.shot_count = q->shot_count;
    backend.data_count = cuda_data_count; backend.open = cuda_open;
    backend.apply_j = cuda_apply_j; backend.apply_jt = cuda_apply_jt;
    backend.illuminate = cuda_illuminate; backend.close = cuda_close; backend.sum = cuda_sum;
    backend.epsilon = cuda_epsilon; backend.error = cuda_error; backend.trace_offsets = cuda_offsets;
    status = denise_elastic_psv_lsrtm_run(&backend, data, options, result);
    if (state.context) denise_cuda_m9_destroy(&state.context);
    free(data);
    return status;
}
