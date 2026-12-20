/* SH-SPATFILTER-01 harness for the public operator API of
 * docs/sh_spatfilter_01_contract.md, section 3. It only distributes the
 * global inputs, calls begin_stage and apply, and writes raw results; the
 * expectations live in tests/test_sh_spatfilter_01_unit.py.
 *
 * Usage: mpiexec -n <NPROCX*NPROCY> harness <case.bin> <output_prefix>
 *
 * Case file:
 *   int32   magic, nxg, nyg, nprocx, nprocy, mode, invmat1, nvec
 *   float32 wd_damp, wd_damp1, fc_end, dh
 *   float32 base_primary, base_rho, mask   [nyg][nxg] each (row J outer)
 *   float64 nvec input fields [nyg][nxg]
 * Output <output_prefix>.<rank>:
 *   int32   magic, rank, pos_x, pos_y, nx, ny, begin_status, nvec
 *   float64 cbar, sx_min, sx_max, sz_min, sz_max
 *   per field: int32 status, float64 [ny][nx] own cells of S v
 */
#include "fd.h"

#include <stdint.h>

#define CASE_MAGIC 0x31465053
#define RESULT_MAGIC 0x52465053

void err(char err_text[]) {
    fprintf(stderr, "unexpected err(): %s\n", err_text);
    exit(91);
}

static void fail(const char *message) {
    fprintf(stderr, "harness: %s\n", message);
    MPI_Abort(MPI_COMM_WORLD, 2);
}

static float **local_field(FILE *s, float *global, int nxg, int nyg, int nx, int ny,
                           int px, int py) {
    float **m = (float **)malloc((size_t)(ny + 2) * sizeof(*m));
    int i, j;
    if (m == NULL) fail("memory");
    if (fread(global, sizeof(float), (size_t)nxg * nyg, s) != (size_t)nxg * nyg) fail("field");
    for (j = 0; j < ny + 2; ++j) {
        m[j] = (float *)calloc((size_t)(nx + 2), sizeof(float));
        if (m[j] == NULL) fail("memory");
    }
    for (j = 1; j <= ny; ++j)
        for (i = 1; i <= nx; ++i)
            m[j][i] = global[(size_t)(py * ny + j - 1) * nxg + (size_t)(px * nx + i - 1)];
    return m;
}

int main(int argc, char **argv) {
    int32_t h[8], o[8];
    float p[4], *gf;
    double *gd, *local, stats[5];
    int rank, size, nxg, nyg, npx, npy, mode, invmat1, nvec, nx, ny, px, py, k, i, j, st;
    float **primary, **rho, **mask;
    struct visco_sh_exact_spatfilter f;
    char path[4096];
    FILE *s, *out;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (argc != 3) fail("usage");
    s = fopen(argv[1], "rb");
    if (s == NULL) fail("case");
    if (fread(h, sizeof(int32_t), 8, s) != 8 || h[0] != CASE_MAGIC) fail("header");
    nxg = h[1]; nyg = h[2]; npx = h[3]; npy = h[4]; mode = h[5]; invmat1 = h[6]; nvec = h[7];
    if (fread(p, sizeof(float), 4, s) != 4) fail("parameters");
    if (npx * npy != size || nxg % npx || nyg % npy) fail("decomposition");
    nx = nxg / npx; ny = nyg / npy; px = rank % npx; py = rank / npx;
    gf = (float *)malloc((size_t)nxg * nyg * sizeof(float));
    gd = (double *)malloc((size_t)nxg * nyg * sizeof(double));
    local = (double *)malloc((size_t)nx * ny * sizeof(double));
    if (gf == NULL || gd == NULL || local == NULL) fail("memory");
    primary = local_field(s, gf, nxg, nyg, nx, ny, px, py);
    rho = local_field(s, gf, nxg, nyg, nx, ny, px, py);
    mask = local_field(s, gf, nxg, nyg, nx, ny, px, py);

    memset(&f, 0, sizeof(f));
    st = visco_sh_exact_spatfilter_begin_stage(&f, mode, p[0], p[1], p[2], p[3], invmat1,
            primary, rho, mask, nx, ny, px, py, nxg, nyg);
    snprintf(path, sizeof(path), "%s.%d", argv[2], rank);
    out = fopen(path, "wb");
    if (out == NULL) fail("output");
    o[0] = RESULT_MAGIC; o[1] = rank; o[2] = px; o[3] = py; o[4] = nx; o[5] = ny;
    o[6] = st; o[7] = nvec;
    fwrite(o, sizeof(int32_t), 8, out);
    stats[0] = f.cbar; stats[1] = f.sx_min; stats[2] = f.sx_max;
    stats[3] = f.sz_min; stats[4] = f.sz_max;
    fwrite(stats, sizeof(double), 5, out);
    for (k = 0; k < nvec; ++k) {
        int32_t status;
        if (fread(gd, sizeof(double), (size_t)nxg * nyg, s) != (size_t)nxg * nyg) fail("vector");
        for (j = 1; j <= ny; ++j)
            for (i = 1; i <= nx; ++i)
                local[(size_t)(j - 1) * nx + (i - 1)] =
                        gd[(size_t)(py * ny + j - 1) * nxg + (size_t)(px * nx + i - 1)];
        status = (st == 0) ? visco_sh_exact_spatfilter_apply(&f, local) : st;
        fwrite(&status, sizeof(int32_t), 1, out);
        fwrite(local, sizeof(double), (size_t)nx * ny, out);
    }
    fclose(out);
    fclose(s);
    visco_sh_exact_spatfilter_free(&f);
    MPI_Finalize();
    return 0;
}
