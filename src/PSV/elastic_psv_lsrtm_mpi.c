/* A-2 LSRTM: collective MPI backend over the M9d2 operator (owned tiles). */
#include "denise_elastic_psv_lsrtm_mpi.h"
#include "denise_elastic_psv_image_conditioning.h"
#include "elastic_psv_illumination_accumulate.h"

#include <stdlib.h>
#include <string.h>

struct mpi_backend {
    const struct denise_elastic_psv_migration_request *request;
    MPI_Comm comm;
    int px, py, rank, size, local_nx, local_ny, local_receivers, epsilon_failed;
    struct denise_elastic_psv_born_mpi *context;
};

static size_t mpi_data_count(void *state, int shot) {
    struct mpi_backend *b = (struct mpi_backend *)state;
    (void)shot;
    return (size_t)b->request->nt * (size_t)b->local_receivers * 2u;
}

static int mpi_open(void *state, int shot, float *background) {
    struct mpi_backend *b = (struct mpi_backend *)state;
    const struct denise_elastic_psv_migration_request *q = b->request;
    const struct denise_elastic_psv_migration_shot *s = &q->shots[shot];
    struct denise_elastic_psv_born_mpi_config c;
    memset(&c, 0, sizeof(c));
    c.communicator = b->comm; c.nprocx = b->px; c.nprocy = b->py;
    c.global.nx = q->nx; c.global.ny = q->ny; c.global.nt = q->nt; c.global.fw = q->fw;
    c.global.dh = q->dh; c.global.dt = q->dt; c.global.l = q->l; c.global.invmat1 = q->invmat1;
    c.global.fdorder = q->fdorder; c.global.ndt = q->ndt; c.global.dtinv = q->dtinv;
    c.global.free_surface = q->free_surface; c.global.boundary = q->boundary;
    c.global.mpi_size = q->mpi_size; c.global.receiver_components = q->receiver_components;
    c.global.lambda = q->lambda; c.global.mu = q->mu; c.global.rho = q->rho;
    c.global.cpml_enabled = q->cpml_enabled; c.global.pml_reflection = q->pml_reflection;
    c.global.pml_power = q->pml_power; c.global.pml_kmax = q->pml_kmax;
    c.global.pml_fpml = q->pml_fpml; c.global.pml_damping_speed = q->pml_damping_speed;
    c.global.source_i = s->source_i; c.global.source_j = s->source_j;
    c.global.source_samples = s->source_samples; c.global.receiver_count = s->receiver_count;
    c.global.receiver_i = s->receiver_i; c.global.receiver_j = s->receiver_j;
    b->epsilon_failed = 0;
    if (denise_elastic_psv_born_mpi_create(&c, &b->context) != 0) return -1;
    if (denise_elastic_psv_born_mpi_select_backend(b->context, q->nt < 32 ? q->nt : 32) != 0) return -1;
    return denise_elastic_psv_born_mpi_prepare(b->context, background);
}

static int mpi_apply_j(void *state, const float *dl, const float *dm, float *data) {
    struct mpi_backend *b = (struct mpi_backend *)state;
    return denise_elastic_psv_born_mpi_apply_j(b->context, dl, dm, data);
}

static int mpi_apply_jt(void *state, const float *data, double *gl, double *gm) {
    struct mpi_backend *b = (struct mpi_backend *)state;
    return denise_elastic_psv_born_mpi_apply_jt(b->context, data, gl, gm);
}

static int mpi_illuminate(void *state, double *w, double *wl, double *wm) {
    struct mpi_backend *b = (struct mpi_backend *)state;
    struct denise_elastic_psv_illumination_maps maps;
    size_t cells = (size_t)b->local_nx * (size_t)b->local_ny;
    maps.w = w; maps.wl = wl; maps.wm = wm; maps.cells = cells;
    if (w) memset(w, 0, cells * sizeof(double));
    if (wl) memset(wl, 0, cells * sizeof(double));
    if (wm) memset(wm, 0, cells * sizeof(double));
    return denise_elastic_psv_born_mpi_visit_background(
        b->context, denise_elastic_psv_illumination_maps_visitor, &maps);
}

static int mpi_close(void *state) {
    struct mpi_backend *b = (struct mpi_backend *)state;
    denise_elastic_psv_born_mpi_destroy(&b->context);
    return 0;
}

static int mpi_sum(void *state, double *values, int count) {
    struct mpi_backend *b = (struct mpi_backend *)state;
    return MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_DOUBLE, MPI_SUM, b->comm) == MPI_SUCCESS ? 0 : -1;
}

/* eps = kappa * median over the GLOBAL grid: gather tiles on rank 0. */
static int mpi_epsilon(void *state, const double *w, double kappa, double *eps) {
    struct mpi_backend *b = (struct mpi_backend *)state;
    size_t local = (size_t)b->local_nx * (size_t)b->local_ny, total = local * (size_t)b->size;
    double *tiles = NULL, *global = NULL, value[2] = {0.0, 0.0};
    int r, j;
    if (b->rank == 0) {
        tiles = malloc(total * sizeof(double));
        global = malloc(total * sizeof(double));
    }
    MPI_Gather((void *)w, (int)local, MPI_DOUBLE, tiles, (int)local, MPI_DOUBLE, 0, b->comm);
    if (b->rank == 0) {
        if (!tiles || !global) value[1] = 1.0;
        else {
            int gx = b->local_nx * b->px;
            for (r = 0; r < b->size; ++r)
                for (j = 0; j < b->local_ny; ++j)
                    memcpy(global + (size_t)(r / b->px * b->local_ny + j) * (size_t)gx + (size_t)(r % b->px) * (size_t)b->local_nx,
                           tiles + (size_t)r * local + (size_t)j * (size_t)b->local_nx,
                           (size_t)b->local_nx * sizeof(double));
            value[1] = denise_elastic_psv_illumination_epsilon(global, total, kappa, &value[0]) != 0;
        }
    }
    free(tiles); free(global);
    MPI_Bcast(value, 2, MPI_DOUBLE, 0, b->comm);
    *eps = value[0];
    b->epsilon_failed = value[1] != 0.0;
    return b->epsilon_failed ? -1 : 0;
}

/* Local traces in the order of the trace scatter: receivers of this tile. */
static int mpi_offsets(void *state, int shot, double *offset) {
    struct mpi_backend *b = (struct mpi_backend *)state;
    const struct denise_elastic_psv_migration_shot *s = &b->request->shots[shot];
    int k, n = 0;
    for (k = 0; k < s->receiver_count; ++k)
        if (s->receiver_i[k] / b->local_nx + b->px * (s->receiver_j[k] / b->local_ny) == b->rank)
            offset[n++] = (double)b->request->dh * (double)(s->receiver_i[k] - s->source_i);
    return n == b->local_receivers ? 0 : -1;
}

static const char *mpi_error(void *state) {
    struct mpi_backend *b = (struct mpi_backend *)state;
    return b->epsilon_failed ? "illumination epsilon (kappa * median W) is not finite and positive"
                             : denise_elastic_psv_born_mpi_last_error();
}

int denise_elastic_psv_lsrtm_mpi(
        const struct denise_elastic_psv_migration_request *q, MPI_Comm comm, int px, int py,
        const struct denise_elastic_psv_lsrtm_options *options,
        struct denise_elastic_psv_lsrtm_result *result) {
    struct mpi_backend state;
    struct denise_elastic_psv_lsrtm_backend backend;
    const float **data = NULL;
    int s, k, bad, any, status;
    if (result) memset(result, 0, sizeof(*result));
    memset(&state, 0, sizeof(state));
    if (comm == MPI_COMM_NULL) return -1;
    MPI_Comm_rank(comm, &state.rank);
    MPI_Comm_size(comm, &state.size);
    bad = !q || !options || !result || px < 1 || py < 1 || (long long)px * py != state.size
          || q->nx % px != 0 || q->ny % py != 0 || q->shot_count < 1 || !q->shots;
    MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, comm);
    if (any) return -1;
    state.request = q; state.comm = comm; state.px = px; state.py = py;
    state.local_nx = q->nx / px; state.local_ny = q->ny / py;
    for (k = 0; k < q->shots[0].receiver_count; ++k)
        if (q->shots[0].receiver_i[k] / state.local_nx + px * (q->shots[0].receiver_j[k] / state.local_ny) == state.rank)
            state.local_receivers++;
    data = (const float **)malloc((size_t)q->shot_count * sizeof(*data));
    bad = !data;
    MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, comm);
    if (any) { free(data); return -1; }
    for (s = 0; s < q->shot_count; ++s) data[s] = q->shots[s].migration_data;
    memset(&backend, 0, sizeof(backend));
    backend.state = &state; backend.cells = (size_t)state.local_nx * (size_t)state.local_ny;
    backend.shot_count = q->shot_count; backend.data_count = mpi_data_count;
    backend.open = mpi_open; backend.apply_j = mpi_apply_j; backend.apply_jt = mpi_apply_jt;
    backend.illuminate = mpi_illuminate; backend.close = mpi_close; backend.sum = mpi_sum;
    backend.epsilon = mpi_epsilon; backend.error = mpi_error; backend.trace_offsets = mpi_offsets;
    status = denise_elastic_psv_lsrtm_run(&backend, data, options, result);
    denise_elastic_psv_born_mpi_destroy(&state.context);
    free(data);
    bad = status != 0;
    MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, comm);
    if (any && !bad) denise_elastic_psv_lsrtm_result_destroy(result);
    return any ? -1 : 0;
}
