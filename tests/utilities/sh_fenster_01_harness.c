/* SH-FENSTER-01 unit harness (tests/test_sh_fenster_01_unit.py) for the
 * misfit over several windows (src/SH/exact_sh_misfit.h) and for the window
 * table (src/SH/visco_sh_exact_windows.c), without the DENISE driver.
 *
 *   mpiexec -n P harness misfit <input> <output> [<input> <output> ...]
 *     input (binary): int windows, ntr, nt, single; double floor;
 *       double factor[windows]; float syn[ntr*nt], obs[ntr*nt];
 *       double w[windows*ntr*nt].  The traces are split over the P ranks.
 *     single = 1: exact_sh_ncc_shot with the weights of window 1 instead.
 *     output (rank 0): double J, bar[ntr*nt], trace[windows*ntr*3].
 *   harness table <table> <setup> <output>        (one process, without MPI)
 *     setup (text): stagemax stage nshots nrec nt dt dh, TIME_FILT
 *       OFFSET_MUTE OFFSETC INV_STF OFFSETC_STF LNORM NKK_SCOPE TIMEWIN,
 *       PICKS_FILE, nshots source positions (m), nrec receiver nodes.
 *     prints "load|config|prepare <status> <reason>" up to the first failure
 *     and the stage lines of the program; output (binary): the weights
 *       double w[nshots*windows*nrec*nt]. */

#include "fd.h"
#include "exact_sh_misfit.h"

int NX = 1000, NY = 1000, NPROCX = 1, NPROCY = 1, POS[3] = {0, 0, 0};
int MYID = 0, MYID_SHOT = 0, READREC = 1, NT, TIME_FILT, OFFSET_MUTE, INV_STF;
int LNORM, NKK_SCOPE, TIMEWIN;
float DT, DH, OFFSETC, OFFSETC_STF;

/* The offset range of the source estimation belongs to
 * src/SH/visco_sh_exact_stf_shot.c; here records 209-210 are off. */
int visco_sh_exact_stf_selection_on(void) { return 0; }
int visco_sh_exact_stf_offset_used(float offset) {
    return (OFFSETC_STF == 0.0f) || (offset < OFFSETC_STF);
}
char PICKS_FILE[STRING_SIZE], MISFIT_LOG_FILE[STRING_SIZE] = "unused";
MPI_Comm DOMAIN_COMM = MPI_COMM_WORLD;
FILE *FP;

int **receiver(FILE *fp, int *ntr, int ishot) {
    (void)fp; (void)ntr; (void)ishot;
    MPI_Abort(MPI_COMM_WORLD, 9);
    return NULL;
}

void free_imatrix(int **m, int nrl, int nrh, int ncl, int nch) {
    (void)m; (void)nrl; (void)nrh; (void)ncl; (void)nch;
}

static void need(int ok, int code) {
    int parallel;
    if (ok) return;
    fprintf(stderr, "harness error %d\n", code);
    MPI_Initialized(&parallel);
    if (parallel) MPI_Abort(MPI_COMM_WORLD, code);
    exit(code);
}

static void *get(FILE *fp, size_t size, size_t count) {
    void *data = malloc(size * (count > 0 ? count : 1));
    need(data != NULL && fread(data, size, count, fp) == count, 3);
    return data;
}

static float **rows(float *flat, int ntr, int nt) {
    float **m = (float **)malloc((size_t)(ntr + 1) * sizeof(float *));
    int i;
    for (i = 0; i < ntr; ++i) m[i + 1] = flat + (size_t)i * nt - 1;
    return m;
}

static int misfit(const char *input, const char *output) {
    int rank, size, *head, windows, ntr, nt, first, count, i, n, v, status;
    double *floor_rel, *factor, *w, *local_w, *bar, *trace, *all, *sum, local = 0.0, *out;
    float *syn, *obs, **s, **d;
    size_t total;
    FILE *fp = fopen(input, "rb");

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    need(fp != NULL, 2);
    head = (int *)get(fp, sizeof(int), 4);
    windows = head[0]; ntr = head[1]; nt = head[2];
    floor_rel = (double *)get(fp, sizeof(double), 1);
    factor = (double *)get(fp, sizeof(double), windows);
    syn = (float *)get(fp, sizeof(float), (size_t)ntr * nt);
    obs = (float *)get(fp, sizeof(float), (size_t)ntr * nt);
    w = (double *)get(fp, sizeof(double), (size_t)windows * ntr * nt);
    fclose(fp);
    /* uneven contiguous blocks, possibly empty */
    first = (int)(((long)ntr * rank * rank) / ((long)size * size));
    count = (int)(((long)ntr * (rank + 1) * (rank + 1)) / ((long)size * size)) - first;
    s = rows(syn + (size_t)first * nt, count, nt);
    d = rows(obs + (size_t)first * nt, count, nt);
    local_w = (double *)malloc((size_t)windows * (count + 1) * nt * sizeof(double));
    for (v = 0; v < windows; ++v)
        memcpy(local_w + (size_t)v * count * nt, w + ((size_t)v * ntr + first) * nt,
               (size_t)count * nt * sizeof(double));
    bar = (double *)calloc((size_t)(count + 1) * nt, sizeof(double));
    trace = (double *)calloc((size_t)windows * (count + 1) * 3, sizeof(double));
    if (head[3])
        status = exact_sh_ncc_shot(MPI_COMM_WORLD, 0, *floor_rel, count, nt, s, d, local_w,
                                   bar, &local);
    else {
        need(exact_sh_windows_valid(windows, factor, trace, local_w, 5, 0), 6);
        status = exact_sh_ncc_windows_shot(MPI_COMM_WORLD, *floor_rel, windows, factor, count,
                                           nt, s, d, local_w, bar, trace, &local);
    }
    need(status == 0, 4);
    total = 1 + (size_t)ntr * nt + (size_t)windows * ntr * 3;
    all = (double *)calloc(total, sizeof(double));
    sum = (double *)calloc(total, sizeof(double));
    all[0] = local;
    for (i = 0; i < count; ++i)
        for (n = 0; n < nt; ++n)
            all[1 + (size_t)(first + i) * nt + n] = bar[(size_t)n * count + i];
    out = all + 1 + (size_t)ntr * nt;
    for (v = 0; v < windows; ++v)
        for (i = 0; i < count * 3; ++i)
            out[((size_t)v * ntr + first) * 3 + i] = trace[(size_t)v * count * 3 + i];
    if (size == 1) memcpy(sum, all, total * sizeof(double));   /* keeps the sign of zero */
    else MPI_Reduce(all, sum, (int)total, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        fp = fopen(output, "wb");
        need(fp != NULL && fwrite(sum, sizeof(double), total, fp) == total, 5);
        fclose(fp);
    }
    free(head); free(floor_rel); free(factor); free(syn); free(obs); free(w); free(s); free(d);
    free(local_w); free(bar); free(trace); free(all); free(sum);
    return 0;
}

static int phase(const char *name, int status, const char *reason) {
    printf("%s %d %s\n", name, status, status != 0 ? reason : "ok");
    return status;
}

static int table(const char *file, const char *setup, const char *output) {
    static char reason[8 * STRING_SIZE2];
    struct acq acquisition;
    int stagemax, stage, nshots, nrec, shot, i, windows, *data[4], *local[4];
    float *position[3];
    FILE *fp = fopen(setup, "r");

    need(fp != NULL && fscanf(fp, "%d %d %d %d %d %f %f", &stagemax, &stage, &nshots, &nrec,
                              &NT, &DT, &DH) == 7, 2);
    need(fscanf(fp, "%d %d %f %d %f %d %d %d", &TIME_FILT, &OFFSET_MUTE, &OFFSETC, &INV_STF,
                &OFFSETC_STF, &LNORM, &NKK_SCOPE, &TIMEWIN) == 8, 2);
    need(fscanf(fp, "%73s", PICKS_FILE) == 1, 2);
    for (i = 1; i <= 2; ++i) position[i] = (float *)malloc((size_t)(nshots + 1) * sizeof(float));
    for (i = 1; i <= 3; ++i) {
        data[i] = (int *)calloc((size_t)(nrec + 1), sizeof(int));
        local[i] = (int *)calloc((size_t)(nrec + 1), sizeof(int));
    }
    for (shot = 1; shot <= nshots; ++shot)
        need(fscanf(fp, "%f %f", &position[1][shot], &position[2][shot]) == 2, 2);
    for (i = 1; i <= nrec; ++i) {
        need(fscanf(fp, "%d %d", &data[1][i], &data[2][i]) == 2, 2);
        local[1][i] = data[1][i]; local[2][i] = data[2][i]; local[3][i] = i;
    }
    fclose(fp);
    memset(&acquisition, 0, sizeof(acquisition));
    acquisition.srcpos = position;
    acquisition.recpos = data;
    acquisition.recpos_loc = local;
    if (phase("load", visco_sh_exact_windows_load(file, stagemax, reason, sizeof(reason)), reason) ||
            phase("config", visco_sh_exact_windows_stage_config(stage, reason, sizeof(reason)), reason) ||
            phase("prepare", visco_sh_exact_windows_prepare(stage, nshots, nrec, &acquisition,
                    reason, sizeof(reason)), reason))
        return 0;
    need(visco_sh_exact_windows_stage_begin(stage) == 0, 7);
    windows = visco_sh_exact_windows()->count;
    fp = fopen(output, "wb");
    need(fp != NULL, 5);
    for (shot = 1; shot <= nshots; ++shot) {
        double *weight = NULL;
        size_t total = (size_t)windows * nrec * NT;
        need(visco_sh_exact_windows_shot_weights(&acquisition, shot, nrec, nrec, NT, &weight) == 0, 8);
        need(fwrite(weight, sizeof(double), total, fp) == total, 5);
        free(weight);
    }
    fclose(fp);
    visco_sh_exact_windows_free();
    return 0;
}

int main(int argc, char **argv) {
    int k;
    FP = stdout;
    if (argc == 5 && strcmp(argv[1], "table") == 0) return table(argv[2], argv[3], argv[4]);
    if (argc < 4 || argc % 2 != 0 || strcmp(argv[1], "misfit") != 0) return 2;
    MPI_Init(&argc, &argv);
    for (k = 2; k + 1 < argc; k += 2) misfit(argv[k], argv[k + 1]);
    MPI_Finalize();
    return 0;
}
