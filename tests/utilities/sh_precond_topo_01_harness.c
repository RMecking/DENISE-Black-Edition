/*
 * SH-PRECOND-TOPO-01 unit harness (docs/sh_precond_topo_01_contract.md,
 * sections 3-6): calls the public API of src/SH/visco_sh_exact_precond_topo.c
 * for one subdomain (pos_x, pos_y) of a global grid with NXG columns.  The
 * topography taper is collective; the harness runs as one MPI process, so a
 * subdomain must hold whole columns (pos_y = 0, ny = NYG) for op 3.
 *
 * usage: sh_precond_topo_01_harness <case file> <result file>
 *
 * case (native byte order):
 *   int32 op, nx, ny, pos_x, pos_y, nxg, ntr, fault
 *   float dh, parameter, floor, exponent, clip
 *                                     (parameter: radius op 2, length ops 3, 5)
 *   int32 recpos[ntr][2]              (global 1-based cells I, J)
 *   op 1 (receiver_sum_term):  -
 *   op 2 (receiver_taper):     -
 *   op 3 (topo_taper):         float mask[ny][nx]
 *   op 4 (taper_minimum):      float taper[ny][nx], float other[ny][nx]
 *   op 5 (topo_gain):          float mask[ny][nx]
 *   op 6 (apply_topo_gain):    float taper[ny][nx], float gain[ny][nx]
 * fault: 0 none; 1 first field argument NULL; 2 last row of the first field
 *   NULL; 3 recpos (ops 1, 2) / mask (ops 3, 5) / other (op 4) / gain (op 6)
 *   argument NULL.
 * result: int32 status, halo_ok, nfields, then nfields x float[ny][nx]
 *   ops 1-3, 5: the output field (prefilled with OUT_SENTINEL), ops 3 and 5
 *   also the mask; ops 4, 6: taper.
 * halo_ok is 1 when no cell outside the own nx x ny cells was written.
 */
#include "fd.h"

#define HALO_SENTINEL (-98765.25f)
#define OUT_SENTINEL (-12345.5f)

void err(char err_text[]) {
    fprintf(stderr, "unexpected err(): %s\n", err_text);
    exit(3);
}

static float **field_alloc(int nx, int ny, float value) {
    int i, j;
    float **f = (float **)malloc((size_t)(ny + 2) * sizeof(*f));
    if (f == NULL) return NULL;
    for (j = 0; j < ny + 2; ++j) {
        f[j] = (float *)malloc((size_t)(nx + 2) * sizeof(float));
        if (f[j] == NULL) return NULL;
        for (i = 0; i < nx + 2; ++i) f[j][i] = value;
    }
    return f;
}

static int read_own(FILE *fp, float **f, int nx, int ny) {
    int i, j;
    for (j = 1; j <= ny; ++j)
        for (i = 1; i <= nx; ++i)
            if (fread(&f[j][i], sizeof(float), 1, fp) != 1) return -1;
    return 0;
}

static void fill_own(float **f, int nx, int ny, float value) {
    int i, j;
    for (j = 1; j <= ny; ++j)
        for (i = 1; i <= nx; ++i) f[j][i] = value;
}

static int halo_intact(float **f, int nx, int ny) {
    int i, j;
    for (j = 0; j < ny + 2; ++j)
        for (i = 0; i < nx + 2; ++i)
            if (((j == 0) || (j == ny + 1) || (i == 0) || (i == nx + 1)) &&
                    (f[j][i] != HALO_SENTINEL)) return 0;
    return 1;
}

static void write_own(FILE *fp, float **f, int nx, int ny) {
    int i, j;
    for (j = 1; j <= ny; ++j)
        for (i = 1; i <= nx; ++i) fwrite(&f[j][i], sizeof(float), 1, fp);
}

int main(int argc, char **argv) {
    int head[8], op, nx, ny, pos_x, pos_y, nxg, ntr, fault, k;
    int status = -99, halo = 1, nfields = 0;
    float par[5], **a = NULL, **b = NULL, *saved = NULL;
    int **recpos = NULL;
    FILE *fp;

    MPI_Init(&argc, &argv);
    if (argc != 3) { fprintf(stderr, "usage: see header\n"); return 2; }
    fp = fopen(argv[1], "rb");
    if (fp == NULL) return 4;
    if ((fread(head, sizeof(int), 8, fp) != 8) || (fread(par, sizeof(float), 5, fp) != 5)) {
        fclose(fp); return 4;
    }
    op = head[0]; nx = head[1]; ny = head[2]; pos_x = head[3]; pos_y = head[4];
    nxg = head[5]; ntr = head[6]; fault = head[7];
    if ((nx < 1) || (ny < 1) || (ntr < 0)) { fclose(fp); return 4; }

    recpos = (int **)malloc(4 * sizeof(*recpos));
    recpos[0] = NULL;
    for (k = 1; k <= 3; ++k) recpos[k] = (int *)calloc((size_t)(ntr + 1), sizeof(int));
    for (k = 1; k <= ntr; ++k)
        if ((fread(&recpos[1][k], sizeof(int), 1, fp) != 1) ||
                (fread(&recpos[2][k], sizeof(int), 1, fp) != 1)) { fclose(fp); return 4; }

    a = field_alloc(nx, ny, HALO_SENTINEL);
    b = field_alloc(nx, ny, HALO_SENTINEL);
    if ((a == NULL) || (b == NULL)) { fclose(fp); return 4; }
    if ((op == 3) || (op == 5)) {
        fill_own(a, nx, ny, OUT_SENTINEL);
        if (read_own(fp, b, nx, ny) != 0) { fclose(fp); return 4; }
    } else if ((op == 4) || (op == 6)) {
        if ((read_own(fp, a, nx, ny) != 0) || (read_own(fp, b, nx, ny) != 0)) {
            fclose(fp); return 4;
        }
    } else {
        fill_own(a, nx, ny, OUT_SENTINEL);
    }
    fclose(fp);

    saved = (fault == 2) ? a[ny] : NULL;
    if (fault == 2) a[ny] = NULL;
    if (op == 1) {
        status = visco_sh_exact_build_receiver_sum_term(fault == 1 ? NULL : a, nx, ny, pos_x,
                                                        pos_y, fault == 3 ? NULL : recpos, ntr);
        nfields = 1;
    } else if (op == 2) {
        status = visco_sh_exact_build_receiver_taper(fault == 1 ? NULL : a, nx, ny, pos_x,
                                                     pos_y, par[0], fault == 3 ? NULL : recpos,
                                                     ntr, par[1], par[2]);
        nfields = 1;
    } else if (op == 3) {
        status = visco_sh_exact_build_topo_taper(fault == 1 ? NULL : a, fault == 3 ? NULL : b,
                                                 nx, ny, pos_x, pos_y, nxg, par[0], par[1],
                                                 par[2]);
        nfields = 2;
    } else if (op == 4) {
        status = visco_sh_exact_taper_minimum(fault == 1 ? NULL : a, fault == 3 ? NULL : b,
                                              nx, ny);
        nfields = 1;
    } else if (op == 5) {
        status = visco_sh_exact_build_topo_gain(fault == 1 ? NULL : a, fault == 3 ? NULL : b,
                                                nx, ny, pos_x, pos_y, nxg, par[0], par[1],
                                                par[3], par[4]);
        nfields = 2;
    } else if (op == 6) {
        status = visco_sh_exact_apply_topo_gain(fault == 1 ? NULL : a, fault == 3 ? NULL : b,
                                                nx, ny);
        nfields = 1;
    } else {
        return 5;
    }
    if (fault == 2) a[ny] = saved;
    halo = halo_intact(a, nx, ny) && halo_intact(b, nx, ny);

    fp = fopen(argv[2], "wb");
    if (fp == NULL) return 6;
    fwrite(&status, sizeof(int), 1, fp);
    fwrite(&halo, sizeof(int), 1, fp);
    fwrite(&nfields, sizeof(int), 1, fp);
    write_own(fp, a, nx, ny);
    if ((op == 3) || (op == 5)) write_own(fp, b, nx, ny);
    fclose(fp);
    MPI_Finalize();
    return 0;
}
