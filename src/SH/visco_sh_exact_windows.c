/* SH-FENSTER-01: several time windows per trace in the exact visco-SH FWI.
 *
 * The table of record 208 gives every workflow stage up to six windows with
 * their own offset range, weight, pick files and kill list.  This file reads
 * and checks the table, forms the data weights of all windows of a shot and
 * writes the two reports.  The misfit itself is exact_sh_ncc_windows_shot
 * (exact_sh_misfit.h).  Pick and kill files are read once, before the first
 * iteration.  Contract: docs/sh_fenster_01_contract.md. */

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fd.h"
#include "exact_sh_receivers.h"
#include "exact_sh_misfit.h"

#define ENTRIES 10       /* entries of a table row */
#define LINE_LENGTH 2048
#define REPORTED 4       /* per window and trace: observed energy in the
                          * window (0/1), offset, correlation, energy share */

struct window_row {
    int given;
    float from, to, flank, offset_min, offset_max, weight;
    char picks_name[STRING_SIZE2], kill_name[STRING_SIZE2];
    float **picks;              /* [shot][global receiver] */
    unsigned char **killed;     /* [shot][global receiver]; NULL: no kill file */
    long traces, empty_shots, cut, outside;     /* counts over all shots */
};

struct window_stage {
    int count;
    struct window_row row[EXACT_SH_WINDOWS_MAX];
};

static struct {
    int stagemax, nshots;
    struct window_stage *stages;            /* [stagemax + 1] */
    struct window_stage *now;               /* current stage; NULL: no windows */
    int *receivers;                         /* [nshots + 1], global, per shot */
    struct visco_sh_exact_window_set set;
    double factor[EXACT_SH_WINDOWS_MAX];
    double *trace;
    double **recorded;                      /* [nshots + 1], on the group root */
} table;

static int fail(char *reason, size_t size, const char *format, ...) {
    char text[4 * STRING_SIZE2];
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(text, sizeof(text), format, arguments);
    va_end(arguments);
    snprintf(reason, size, "Exact viscoelastic SH FWI: SH_WINDOWS_FILE (record 208): %s", text);
    return -1;
}

static void default_reason(char *reason, size_t size) {
    snprintf(reason, size, "Exact viscoelastic SH FWI: SH_WINDOWS_FILE (record 208): "
             "the check failed on another process.");
}

static void free_recorded(void) {
    int shot;
    if (table.recorded != NULL)
        for (shot = 1; shot <= table.nshots; ++shot) {
            free(table.recorded[shot]);
            table.recorded[shot] = NULL;
        }
}

void visco_sh_exact_windows_free(void) {
    int stage, v, shot;
    free_recorded();
    for (stage = 1; (table.stages != NULL) && (stage <= table.stagemax); ++stage)
        for (v = 0; v < EXACT_SH_WINDOWS_MAX; ++v) {
            struct window_row *row = &table.stages[stage].row[v];
            for (shot = 1; shot <= table.nshots; ++shot) {
                if (row->picks != NULL) free(row->picks[shot]);
                if (row->killed != NULL) free(row->killed[shot]);
            }
            free(row->picks);
            free(row->killed);
        }
    free(table.stages);
    free(table.receivers);
    free(table.trace);
    free(table.recorded);
    memset(&table, 0, sizeof(table));
}

/* ------------------------------------------------------------- the table */

static int number(const char *text, float *value) {
    char *end;
    *value = strtof(text, &end);
    return (end != text) && (*end == '\0') && isfinite(*value);
}

static int integer(const char *text, int *value) {
    char *end;
    long parsed = strtol(text, &end, 10);
    *value = (int)parsed;
    return (end != text) && (*end == '\0') && ((long)*value == parsed);
}

static int read_row(char *entry[ENTRIES], int line, char *reason, size_t size) {
    static const char *names[6] = {"from", "to", "flank", "offset_min", "offset_max", "weight"};
    struct window_row *row;
    float value[6];
    int stage, window, k;

    if (!integer(entry[0], &stage) || !integer(entry[1], &window))
        return fail(reason, size, "line %d: stage and window must be integers.", line);
    if ((stage < 1) || (stage > table.stagemax))
        return fail(reason, size, "line %d: stage %d does not exist; the workflow file has %d "
                    "stage(s).", line, stage, table.stagemax);
    if ((window < 1) || (window > EXACT_SH_WINDOWS_MAX))
        return fail(reason, size, "line %d: window %d; windows are numbered 1 to %d.",
                    line, window, EXACT_SH_WINDOWS_MAX);
    for (k = 0; k < 6; ++k)
        if (!number(entry[2 + k], &value[k]))
            return fail(reason, size, "line %d: %s is not a finite number.", line, names[k]);
    if (!(value[0] < value[1]))
        return fail(reason, size, "line %d: from must be smaller than to.", line);
    if (!(value[2] > 0.0f))
        return fail(reason, size, "line %d: flank must be > 0.", line);
    if (!(value[3] >= 0.0f) || !(value[3] < value[4]))
        return fail(reason, size, "line %d: 0 <= offset_min < offset_max is required.", line);
    if (!(value[5] >= 0.0f))
        return fail(reason, size, "line %d: weight must be >= 0.", line);
    if ((strlen(entry[8]) >= STRING_SIZE2) || (strlen(entry[9]) >= STRING_SIZE2))
        return fail(reason, size, "line %d: a file name is longer than %d characters.",
                    line, STRING_SIZE2 - 1);
    row = &table.stages[stage].row[window - 1];
    if (row->given)
        return fail(reason, size, "line %d: window %d of stage %d is given twice.",
                    line, window, stage);
    row->given = 1;
    row->from = value[0]; row->to = value[1]; row->flank = value[2];
    row->offset_min = value[3]; row->offset_max = value[4]; row->weight = value[5];
    strcpy(row->picks_name, entry[8]);
    strcpy(row->kill_name, entry[9]);
    table.stages[stage].count++;
    return 0;
}

/* Reads the table on this process.  Local status with reason. */
int visco_sh_exact_windows_load(const char *file, int stagemax, char *reason, size_t size) {
    char line[LINE_LENGTH], *entry[ENTRIES], *text, *comment;
    int count, lines = 0, rows = 0, status = 0, stage, v;
    FILE *fp;

    default_reason(reason, size);
    visco_sh_exact_windows_free();
    table.stages = (struct window_stage *)calloc((size_t)stagemax + 1, sizeof(*table.stages));
    if (table.stages == NULL) return fail(reason, size, "memory allocation failed.");
    table.stagemax = stagemax;
    fp = fopen(file, "r");
    if (fp == NULL) return fail(reason, size, "the table file %s cannot be opened.", file);
    while ((status == 0) && (fgets(line, sizeof(line), fp) != NULL)) {
        ++lines;
        if ((strchr(line, '\n') == NULL) && (strlen(line) == sizeof(line) - 1)) {
            status = fail(reason, size, "line %d is too long.", lines);
            break;
        }
        comment = strchr(line, '#');
        if (comment != NULL) *comment = '\0';
        count = 0;
        for (text = strtok(line, " \t\r\n"); text != NULL; text = strtok(NULL, " \t\r\n")) {
            if (count < ENTRIES) entry[count] = text;
            ++count;
        }
        if (count == 0) continue;
        if (count != ENTRIES)
            status = fail(reason, size, "line %d has %d entries; %d are required (stage window "
                          "from to flank offset_min offset_max weight picks kill).",
                          lines, count, ENTRIES);
        else
            status = read_row(entry, lines, reason, size);
        ++rows;
    }
    if ((status == 0) && ferror(fp)) status = fail(reason, size, "the table file %s cannot be read.", file);
    fclose(fp);
    if ((status == 0) && (rows == 0)) status = fail(reason, size, "the table file %s has no row.", file);
    for (stage = 1; (status == 0) && (stage <= stagemax); ++stage) {
        struct window_stage *st = &table.stages[stage];
        int positive = 0;
        for (v = 0; (status == 0) && (v < st->count); ++v) {
            if (!st->row[v].given)
                status = fail(reason, size, "the windows of stage %d must be numbered 1 to n "
                              "without gaps.", stage);
            if (st->row[v].weight > 0.0f) positive = 1;
        }
        if ((status == 0) && (st->count > 0) && !positive)
            status = fail(reason, size, "stage %d needs a window with weight > 0.", stage);
    }
    return status;
}

int visco_sh_exact_windows_in_stage(int stage) {
    return ((table.stages != NULL) && (stage >= 1) && (stage <= table.stagemax)) ?
           table.stages[stage].count : 0;
}

/* Conditions on the controls of a stage, after its workflow row was read. */
int visco_sh_exact_windows_stage_config(int stage, char *reason, size_t size) {
    extern int LNORM, NKK_SCOPE, INV_STF, TIMEWIN;
    default_reason(reason, size);
    if (visco_sh_exact_windows_in_stage(stage) == 0) return 0;
    if (LNORM != 5)
        return fail(reason, size, "stage %d has windows and requires LNORM 5 (configured: %d).",
                    stage, LNORM);
    if (NKK_SCOPE != 0)
        return fail(reason, size, "stage %d has windows and requires NKK_SCOPE (record 176) 0 "
                    "(configured: %d).", stage, NKK_SCOPE);
    if ((INV_STF != 0) && (INV_STF != 3))
        return fail(reason, size, "stage %d has windows and requires INV_STF 0 or 3 "
                    "(configured: %d).", stage, INV_STF);
    if (TIMEWIN != 0)
        return fail(reason, size, "stage %d has windows and requires TIMEWIN 0 in the workflow "
                    "file (configured: %d).", stage, TIMEWIN);
    if ((INV_STF == 3) && !(table.stages[stage].row[0].weight > 0.0f))
        return fail(reason, size, "stage %d estimates the source signal from window 1, which "
                    "needs weight > 0.", stage);
    return 0;
}

/* ---------------------------------------------------- traces of a window */

/* Last evaluated sample; the misfit runs over k = 2..last (SH-S2: with
 * TIME_FILT 1 the last sample is not filtered and has weight 0). */
static int last_sample(void) {
    extern int NT, TIME_FILT;
    return (TIME_FILT == 1) ? NT - 1 : NT;
}

/* Full part [lo, hi] of the window on a trace. */
static void full_part(const struct window_row *row, int shot, int global,
                      double *lo, double *hi) {
    double pick = (double)row->picks[shot][global];
    *lo = pick + (double)row->from;
    *hi = pick + (double)row->to;
}

enum { TRACE_LEFT_OUT = 0, TRACE_ACTIVE = 1, TRACE_OUTSIDE_RECORD = 2 };

/* Contract section 3: offset range, kill list, offset mute of the stage, and
 * at least one evaluated sample in the full part. */
static int trace_state(const struct window_row *row, int shot, int global, float offset) {
    extern int OFFSET_MUTE;
    extern float DT, OFFSETC;
    double lo, hi;
    int k, last = last_sample();

    if (!(offset >= row->offset_min) || !(offset < row->offset_max)) return TRACE_LEFT_OUT;
    if ((row->killed != NULL) && row->killed[shot][global]) return TRACE_LEFT_OUT;
    if (visco_sh_exact_offset_muted(offset, OFFSET_MUTE, OFFSETC)) return TRACE_LEFT_OUT;
    full_part(row, shot, global, &lo, &hi);
    for (k = 2; k <= last; ++k) {
        double t = (double)k * (double)DT;
        if (t > hi) break;
        if (t >= lo) return TRACE_ACTIVE;
    }
    return TRACE_OUTSIDE_RECORD;
}

static int read_files(struct window_row *row, int stage, int window, int shot, int count,
                      FILE *kill, char *reason, size_t size) {
    extern char PICKS_FILE[STRING_SIZE];
    const char *stem = (strcmp(row->picks_name, "-") == 0) ? PICKS_FILE : row->picks_name;
    int i, value;

    row->picks[shot] = (float *)malloc((size_t)(count + 1) * sizeof(float));
    if (row->picks[shot] == NULL) return fail(reason, size, "memory allocation failed.");
    if (visco_sh_exact_read_picks(stem, shot, count, row->picks[shot]) != 0)
        return fail(reason, size, "stage %d window %d: the pick file %s%d.dat cannot be read or "
                    "holds fewer than %d finite times.", stage, window, stem, shot, count);
    if (kill == NULL) return 0;
    row->killed[shot] = (unsigned char *)malloc((size_t)(count + 1));
    if (row->killed[shot] == NULL) return fail(reason, size, "memory allocation failed.");
    for (i = 1; i <= count; ++i) {
        if ((fscanf(kill, "%d", &value) != 1) || ((value != 0) && (value != 1)))
            return fail(reason, size, "stage %d window %d: the kill file %s needs one row per "
                        "shot with a number 0 or 1 per receiver (shot %d, receiver %d).",
                        stage, window, row->kill_name, shot, i);
        row->killed[shot][i] = (unsigned char)value;
    }
    return 0;
}

/* Files, counts and the conditions 5-7 of the contract for one shot. */
static int prepare_shot(int stage, int shot, int count, int **recpos, float **srcpos,
                        FILE *kill[EXACT_SH_WINDOWS_MAX], char *reason, size_t size) {
    extern int INV_STF;
    extern float DH, DT;
    struct window_stage *st = &table.stages[stage];
    int active[EXACT_SH_WINDOWS_MAX] = {0};
    int v, u, i, estimation = 0;

    table.receivers[shot] = count;
    for (v = 0; v < st->count; ++v)
        if (read_files(&st->row[v], stage, v + 1, shot, count, kill[v], reason, size) != 0)
            return -1;
    for (i = 1; i <= count; ++i) {
        float offset = visco_sh_exact_trace_offset(recpos, i, srcpos[1][shot],
                                                   srcpos[2][shot], DH);
        int state[EXACT_SH_WINDOWS_MAX];
        double lo[EXACT_SH_WINDOWS_MAX], hi[EXACT_SH_WINDOWS_MAX];
        for (v = 0; v < st->count; ++v) {
            struct window_row *row = &st->row[v];
            state[v] = trace_state(row, shot, i, offset);
            full_part(row, shot, i, &lo[v], &hi[v]);
            if (state[v] == TRACE_OUTSIDE_RECORD) row->outside++;
            if (state[v] != TRACE_ACTIVE) continue;
            active[v]++;
            row->traces++;
            if (hi[v] > (double)last_sample() * (double)DT) row->cut++;
            if ((v == 0) && visco_sh_exact_stf_offset_used(offset)) estimation++;
            for (u = 0; u < v; ++u)
                if ((state[u] == TRACE_ACTIVE) && (row->weight > 0.0f) &&
                        (st->row[u].weight > 0.0f) &&
                        (fmax(lo[u], lo[v]) < fmin(hi[u], hi[v])))
                    return fail(reason, size, "stage %d: windows %d and %d overlap on shot %d, "
                                "trace %d (%g .. %g s and %g .. %g s). Windows with weight > 0 "
                                "must not share data.", stage, u + 1, v + 1, shot, i,
                                lo[u], hi[u], lo[v], hi[v]);
        }
    }
    for (v = 0; v < st->count; ++v)
        if (active[v] == 0) st->row[v].empty_shots++;
    if ((INV_STF == 3) && (estimation == 0))
        return fail(reason, size, "stage %d: shot %d has no trace in window 1 for the source "
                    "estimation of INV_STF 3 (offset range, kill file, OFFSET_MUTE, "
                    "OFFSETC_STF, record length).", stage, shot);
    if ((INV_STF == 3) && visco_sh_exact_stf_selection_on() &&
            (estimation < VISCO_SH_EXACT_STF_MIN_TRACES))
        return fail(reason, size, "stage %d: shot %d has %d traces in window 1 for the source "
                    "estimation; STF_TRACE_NORM and STF_OFFSET_MIN (records 209-210) need at "
                    "least %d.", stage, shot, estimation, VISCO_SH_EXACT_STF_MIN_TRACES);
    return 0;
}

/* Reads the pick and kill files of a stage and checks its windows on every
 * trace of every shot.  Call on every process after the workflow row of the
 * stage was read; collective with READREC 2 (receiver()).  Local status. */
int visco_sh_exact_windows_prepare(int stage, int nshots, int nrec_global,
        const struct acq *acquisition, char *reason, size_t size) {
    extern int READREC;
    extern FILE *FP;
    struct window_stage *st = &table.stages[stage];
    FILE *kill[EXACT_SH_WINDOWS_MAX] = {NULL};
    int v, shot, status = 0;

    default_reason(reason, size);
    if (visco_sh_exact_windows_in_stage(stage) == 0) return 0;
    if (table.receivers == NULL) {
        table.nshots = nshots;
        table.receivers = (int *)calloc((size_t)nshots + 1, sizeof(int));
        table.recorded = (double **)calloc((size_t)nshots + 1, sizeof(double *));
    }
    if ((table.receivers == NULL) || (table.recorded == NULL) || (table.nshots != nshots))
        status = fail(reason, size, "memory allocation failed.");
    for (v = 0; (status == 0) && (v < st->count); ++v) {
        struct window_row *row = &st->row[v];
        row->picks = (float **)calloc((size_t)nshots + 1, sizeof(float *));
        if (row->picks == NULL) status = fail(reason, size, "memory allocation failed.");
        if (strcmp(row->kill_name, "-") == 0) continue;
        row->killed = (unsigned char **)calloc((size_t)nshots + 1, sizeof(unsigned char *));
        if (row->killed == NULL) status = fail(reason, size, "memory allocation failed.");
        kill[v] = fopen(row->kill_name, "r");
        if (kill[v] == NULL)
            status = fail(reason, size, "stage %d window %d: the kill file %s cannot be opened.",
                          stage, v + 1, row->kill_name);
    }
    for (shot = 1; shot <= nshots; ++shot) {
        int **recpos = acquisition->recpos, count = nrec_global;
        if (READREC == 2) recpos = receiver(FP, &count, shot);
        if ((status == 0) && !exact_sh_global_receivers_valid(recpos, count))
            status = fail(reason, size, "the receivers of shot %d are not valid.", shot);
        if (status == 0)
            status = prepare_shot(stage, shot, count, recpos, acquisition->srcpos, kill,
                                  reason, size);
        if ((READREC == 2) && (recpos != NULL)) free_imatrix(recpos, 1, 3, 1, count);
    }
    for (v = 0; v < st->count; ++v) {
        char rest;
        if (kill[v] == NULL) continue;
        if ((status == 0) && (fscanf(kill[v], " %c", &rest) == 1))
            status = fail(reason, size, "stage %d window %d: the kill file %s holds more numbers "
                          "than shots and receivers.", stage, v + 1, st->row[v].kill_name);
        fclose(kill[v]);
    }
    for (v = 0; (status == 0) && (v < st->count); ++v)
        if (st->row[v].traces == 0)
            status = fail(reason, size, "stage %d window %d has no trace in any shot.",
                          stage, v + 1);
    return status;
}

/* ------------------------------------------------ evaluation of a shot */

const struct visco_sh_exact_window_set *visco_sh_exact_windows_impl(void) {
    return (table.now != NULL) ? &table.set : NULL;
}

/* Data weights of all windows for the local receivers: window v, receiver i
 * (0-based), sample k at (v*nrec_local + i)*ns + k - 1.  Local status. */
int visco_sh_exact_windows_shot_weights_impl(const struct acq *acquisition,
        int ishot, int nrec_local, int nrec_global, int ns, double **weight) {
    extern int NT;
    extern float DH, DT;
    int v, i, k, last = last_sample();
    size_t traces;

    if ((table.now == NULL) || (ishot < 1) || (ishot > table.nshots) || (ns != NT) ||
            (table.receivers[ishot] != nrec_global)) return -1;
    traces = (size_t)table.now->count * (size_t)(nrec_local > 0 ? nrec_local : 1);
    *weight = (double *)malloc(traces * (size_t)ns * sizeof(double));
    free(table.trace);
    table.trace = (double *)calloc(traces * 3, sizeof(double));
    table.set.trace = table.trace;
    if ((*weight == NULL) || (table.trace == NULL)) return -2;
    for (v = 0; v < table.now->count; ++v) {
        const struct window_row *row = &table.now->row[v];
        for (i = 0; i < nrec_local; ++i) {
            double *w = *weight + ((size_t)v * nrec_local + i) * (size_t)ns;
            int global = acquisition->recpos_loc[3][i + 1];
            float offset = visco_sh_exact_trace_offset(acquisition->recpos, global,
                    acquisition->srcpos[1][ishot], acquisition->srcpos[2][ishot], DH);
            double lo, hi;
            if (trace_state(row, ishot, global, offset) != TRACE_ACTIVE) {
                for (k = 0; k < ns; ++k) w[k] = 0.0;
                continue;
            }
            full_part(row, ishot, global, &lo, &hi);
            visco_sh_exact_window_weights(w, ns, DT, row->flank, lo, hi);
            for (k = last; k < ns; ++k) w[k] = 0.0;
        }
    }
    return 0;
}

/* Collects the per-trace values of the evaluated shot on the root of the shot
 * group.  observed: filtered data of the local receivers.  Collective. */
int visco_sh_exact_windows_record_impl(const struct acq *acquisition, int ishot,
        int nrec_local, int nrec_global, int ns, float **observed) {
    extern int MYID_SHOT;
    extern float DH;
    MPI_Comm group = denise_sh_group_comm();
    size_t size = (size_t)table.now->count * (size_t)nrec_global * REPORTED;
    double *local = (double *)calloc(size, sizeof(double)), *all = NULL;
    int v, i, n, last = last_sample(), status = 0;

    if (MYID_SHOT == 0) all = (double *)calloc(size, sizeof(double));
    if ((local == NULL) || ((MYID_SHOT == 0) && (all == NULL)) || (ns < last)) status = -2;
    status = exact_sh_collective_status(group, "SH-FENSTER-01 report buffers", status);
    if (status != 0) { free(local); free(all); return status; }
    for (v = 0; v < table.now->count; ++v)
        for (i = 0; i < nrec_local; ++i) {
            const double *in = table.trace + ((size_t)v * nrec_local + i) * 3;
            int global = acquisition->recpos_loc[3][i + 1];
            double *out = local + ((size_t)v * nrec_global + global - 1) * REPORTED;
            double energy = 0.0;
            if (in[0] == 0.0) continue;
            for (n = 2; n <= last; ++n)
                energy += (double)observed[i + 1][n] * (double)observed[i + 1][n];
            out[0] = 1.0;
            out[1] = (double)visco_sh_exact_trace_offset(acquisition->recpos, global,
                    acquisition->srcpos[1][ishot], acquisition->srcpos[2][ishot], DH);
            out[2] = in[1];
            out[3] = in[2] / energy;
        }
    if (MPI_Reduce(local, all, (int)size, MPI_DOUBLE, MPI_SUM, 0, group) != MPI_SUCCESS)
        status = exact_sh_abort_phase(group, "SH-FENSTER-01 report", -2);
    free(local);
    if (MYID_SHOT == 0) {
        free(table.recorded[ishot]);
        table.recorded[ishot] = all;
    }
    return status;
}

/* ------------------------------------------------ stages and the reports */

static FILE *open_report(const char *suffix, const char *mode) {
    extern char MISFIT_LOG_FILE[STRING_SIZE];
    char name[STRING_SIZE2];
    snprintf(name, sizeof(name), "%s.%s", MISFIT_LOG_FILE, suffix);
    return fopen(name, mode);
}

/* Both report files with their header, on MYID 0.  Local status. */
int visco_sh_exact_windows_create_reports(void) {
    extern int MYID;
    FILE *fp;
    int failed;
    if (MYID != 0) return 0;
    fp = open_report("windows", "w");
    if (fp == NULL) return -1;
    failed = fprintf(fp, "# DENISE SH windows, format 1\n# stage iteration window weight "
                     "misfit weighted_misfit share traces negative\n") < 0;
    failed |= (fclose(fp) != 0);
    fp = open_report("window_traces", "w");
    if (fp == NULL) return -1;
    failed |= fprintf(fp, "# DENISE SH window traces, format 1\n# stage iteration shot window "
                      "trace offset_m correlation energy_share\n") < 0;
    failed |= (fclose(fp) != 0);
    return failed ? -1 : 0;
}

/* Windows of the stage from now on (none if the table has no row for it). */
int visco_sh_exact_windows_stage_begin(int stage) {
    extern int MYID;
    int v;
    free_recorded();
    table.now = NULL;
    if (visco_sh_exact_windows_in_stage(stage) == 0) return 0;
    if (table.receivers == NULL) return -1;         /* not prepared */
    table.now = &table.stages[stage];
    table.set.count = table.now->count;
    table.set.factor = table.factor;
    for (v = 0; v < table.now->count; ++v) {
        const struct window_row *row = &table.now->row[v];
        table.factor[v] = (double)row->weight;
        if (MYID == 0)
            printf("Exact SH windows: stage %d window %d from %e to %e flank %e offset %g .. %g "
                   "weight %g traces %ld shots_without_trace %ld cut_at_record_end %ld "
                   "outside_record %ld\n", stage, v + 1, row->from, row->to, row->flank,
                   row->offset_min, row->offset_max, row->weight, row->traces,
                   row->empty_shots, row->cut, row->outside);
    }
    return 0;
}

/* Appends the rows of the last evaluation: one per window, and with
 * iteration <= 1 one per shot, window and trace.  MYID 0 writes; with shot
 * groups it takes every shot from the root of the group that computed it.
 * Call on every process.  Local status. */
int visco_sh_exact_windows_report(int stage, int iteration, double objective) {
    extern int MYID, MYID_SHOT;
    extern MPI_Comm DOMAIN_COMM;
    double misfit[EXACT_SH_WINDOWS_MAX] = {0.0};
    long traces[EXACT_SH_WINDOWS_MAX] = {0}, negative[EXACT_SH_WINDOWS_MAX] = {0};
    int groups = visco_sh_exact_group_count(), shot, v, i, failed = 0;
    FILE *fp = NULL;

    if ((table.now == NULL) || (MYID_SHOT != 0)) return 0;
    if ((MYID == 0) && (iteration <= 1)) {
        fp = open_report("window_traces", "a");
        failed = (fp == NULL);
    }
    for (shot = 1; shot <= table.nshots; ++shot) {
        int count = table.receivers[shot], owner = (shot - 1) % groups;
        size_t size = (size_t)table.now->count * (size_t)count * REPORTED;
        double *values = table.recorded[shot];
        if (groups > 1) {
            values = (double *)malloc(size * sizeof(double));
            if (values == NULL)
                return exact_sh_abort_phase(DOMAIN_COMM, "SH-FENSTER-01 report buffers", -2);
            if (owner == visco_sh_exact_group_index())
                memcpy(values, table.recorded[shot], size * sizeof(double));
            if (MPI_Bcast(values, (int)size, MPI_DOUBLE, owner, DOMAIN_COMM) != MPI_SUCCESS)
                return exact_sh_abort_phase(DOMAIN_COMM, "SH-FENSTER-01 report", -2);
        }
        for (v = 0; (MYID == 0) && (v < table.now->count); ++v)
            for (i = 0; i < count; ++i) {
                const double *value = values + ((size_t)v * count + i) * REPORTED;
                if (value[0] == 0.0) continue;
                misfit[v] += 1.0 - value[2];
                traces[v]++;
                if (value[2] < 0.0) negative[v]++;
                if (fp != NULL)
                    failed |= fprintf(fp, "%d %d %d %d %d %.9g %.17g %.17g\n", stage, iteration,
                                      shot, v + 1, i + 1, value[1], value[2], value[3]) < 0;
            }
        if (groups > 1) free(values);
    }
    if (fp != NULL) failed |= (fclose(fp) != 0);
    if (MYID != 0) return 0;
    fp = open_report("windows", "a");
    if (fp == NULL) return -1;
    for (v = 0; v < table.now->count; ++v) {
        double weighted = table.factor[v] * misfit[v];
        failed |= fprintf(fp, "%d %d %d %.9g %.17g %.17g %.17g %ld %ld\n", stage, iteration, v + 1,
                          table.factor[v], misfit[v], weighted,
                          objective > 0.0 ? weighted / objective : 0.0, traces[v],
                          negative[v]) < 0;
    }
    failed |= (fclose(fp) != 0);
    return failed ? -1 : 0;
}
