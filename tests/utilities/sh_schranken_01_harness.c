/* SH-SCHRANKEN-01 harness (docs/sh_schranken_01_contract.md 7 and 8): the
 * production units free cells, blocking, direction, L-BFGS, trial state,
 * projection and both line searches; only the objective is replaced.
 *
 *   harness opt    CASE OUT new lbfgs filter scaling iterations px py
 *   harness cells  CASE OUT alpha scaling
 *   harness search CASE OUT alpha0 scale retries c1 c2 c3 a0 w new
 *   harness symm   CASE OUT filter
 *
 * CASE (text): nxg nyg lower upper eps scalefac stepmax memory, then per
 * cell in reading order: mask value a b p, with
 *   opt     value = start, a, b = c of the objective, p = metric P
 *   cells   value = base, a = step, b = raw gradient
 *   search  value = base, a = step, b = raw gradient
 *   symm    value = blocked (0/1), a = u, b = v, p = metric P
 * Objective of opt: 1/2 sum a (m - c)^2 + 1/4 sum (m_i - m_j)^2 over the
 * neighbour pairs inside the mask.  Objective of search:
 *   J = 1 + c1 alpha + c2 alpha^2 + c3 exp(-((alpha - a0)/w)^2).
 * OUT: one text line per event on rank 0; opt also writes OUT.bin with the
 * global binary32 fields base, gradient, blocked, step and new model of
 * every iteration. */
#include "fd.h"
#include "visco_psv_exact_linesearch.h"
#include "visco_sh_exact_bounds.h"

#include <float.h>

int MYID, MYID_SHOT, NX, NY, IDX = 1, IDY = 1, NCOLORS = 1, POS[3];
float EPSILON, EPSILON_u, EPSILON_rho;
FILE *FP;

static int nxg, nyg, px = 1, py = 1, posx, posy, rank, ranks;
static float lower, upper, eps, scalefac;
static int stepmax, memory;
static float *g_mask, *g_value, *g_a, *g_b, *g_p;    /* global, nyg x nxg */
static int objective_kind;                           /* 0 opt, 1 search */
static double script[5];
static int evaluations;
static FILE *out;
/* base minus the planned step (never projected); for the fault copies */
float **harness_planned;

static float **field(void) {
    float **m = matrix(1, NY, 1, NX);
    int i, j;
    for (j = 1; j <= NY; ++j) for (i = 1; i <= NX; ++i) m[j][i] = 0.0f;
    return m;
}

static size_t gidx(int j, int i) {
    return (size_t)(posy * NY + j - 1) * nxg + (size_t)(posx * NX + i - 1);
}

static void scatter(const float *g, float **m) {
    int i, j;
    for (j = 1; j <= NY; ++j) for (i = 1; i <= NX; ++i) m[j][i] = g[gidx(j, i)];
}

static void gather(float **m, float *g) {
    float *local = (float *)calloc((size_t)nxg * nyg, sizeof(float));
    int i, j;
    for (j = 1; j <= NY; ++j) for (i = 1; i <= NX; ++i) local[gidx(j, i)] = m[j][i];
    MPI_Allreduce(local, g, nxg * nyg, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    free(local);
}

static double model_objective(float **m, float **gradient) {
    float *g = (float *)malloc((size_t)nxg * nyg * sizeof(float));
    double value = 0.0, *d = (double *)calloc((size_t)nxg * nyg, sizeof(double));
    int i, j, k;
    gather(m, g);
    for (j = 0; j < nyg; ++j)
        for (i = 0; i < nxg; ++i) {
            size_t c = (size_t)j * nxg + i;
            double r;
            if (g_mask[c] != 1.0f) continue;
            r = (double)g[c] - (double)g_b[c];
            value += 0.5 * (double)g_a[c] * r * r;
            d[c] += (double)g_a[c] * r;
            for (k = 0; k < 2; ++k) {
                size_t n = k ? c + nxg : c + 1;
                double e;
                if ((k ? j + 1 >= nyg : i + 1 >= nxg) || (g_mask[n] != 1.0f)) continue;
                e = (double)g[c] - (double)g[n];
                value += 0.25 * e * e;
                d[c] += 0.5 * e;
                d[n] -= 0.5 * e;
            }
        }
    if (gradient != NULL)
        for (j = 1; j <= NY; ++j)
            for (i = 1; i <= NX; ++i) gradient[j][i] = (float)d[gidx(j, i)];
    free(g); free(d);
    return value;
}

/* The replaced objective; trial state and projection as in production. */
int visco_sh_exact_trial_objective(
        const struct visco_sh_exact_trial_objective_request *request,
        struct visco_sh_exact_trial_objective_result *result) {
    int status = visco_sh_exact_build_trial_parameter_state(&request->trial_state);
    double a = (double)request->trial_state.alpha;
    if ((status == 0) && (request->project_trial != NULL))
        status = request->project_trial(request->project_context, &request->trial_state);
    if (status != 0) return -1;
    ++evaluations;
    if (objective_kind == 0)
        result->objective = model_objective(request->trial_state.trial_primary, NULL);
    else
        result->objective = 1.0 + script[0] * a + script[1] * a * a +
                script[2] * exp(-((a - script[3]) / script[4]) * ((a - script[3]) / script[4]));
    if (objective_kind == 1 && rank == 0)
        fprintf(out, "evaluated %a %a\n", a, result->objective);
    return 0;
}

static void die(const char *what, int status) {
    fprintf(stderr, "harness: %s failed (%d)\n", what, status);
    MPI_Abort(MPI_COMM_WORLD, 3);
}

static void read_case(const char *name) {
    FILE *fp = fopen(name, "r");
    int k, n;
    if (fp == NULL) die("open case", 0);
    if (fscanf(fp, "%d %d %f %f %f %f %d %d", &nxg, &nyg, &lower, &upper, &eps,
               &scalefac, &stepmax, &memory) != 8) die("case header", 0);
    n = nxg * nyg;
    g_mask = (float *)malloc(n * sizeof(float)); g_value = (float *)malloc(n * sizeof(float));
    g_a = (float *)malloc(n * sizeof(float)); g_b = (float *)malloc(n * sizeof(float));
    g_p = (float *)malloc(n * sizeof(float));
    for (k = 0; k < n; ++k)
        if (fscanf(fp, "%f %f %f %f %f", &g_mask[k], &g_value[k], &g_a[k], &g_b[k],
                   &g_p[k]) != 5) die("case cell", k);
    fclose(fp);
    NX = nxg / px; NY = nyg / py;
    posx = rank % px; posy = rank / px;
    POS[1] = posx; POS[2] = posy;
}

static void dump(FILE *fp, float **m) {
    float *g = (float *)malloc((size_t)nxg * nyg * sizeof(float));
    gather(m, g);
    if (rank == 0) fwrite(g, sizeof(float), (size_t)nxg * nyg, fp);
    free(g);
}

static struct q_tau_mapping mapping;
static float **base[3], **grad[3], **step[3], **trial[4], **mask, **metric, **work[3];

static void allocate(void) {
    static float fl[2] = {0.0f, 10.0f};
    int c, i, j;
    init_q_tau_mapping(&mapping, Q_PARAMETERIZATION_PHYSICAL, 1, fl, 5.0f, 20.0f, 0.5f);
    for (c = 0; c < 3; ++c) {
        base[c] = field(); grad[c] = field(); step[c] = field(); work[c] = field();
        trial[c] = field();
    }
    trial[3] = field();
    mask = field(); metric = field(); harness_planned = field();
    scatter(g_mask, mask);
    scatter(g_p, metric);
    for (j = 1; j <= NY; ++j)
        for (i = 1; i <= NX; ++i) { base[1][j][i] = 2000.0f; base[2][j][i] = 50.0f; }
}

static void trial_request(struct visco_sh_exact_trial_state_request *t) {
    memset(t, 0, sizeof(*t));
    t->nx = NX; t->ny = NY;
    t->primary_bounds_enabled = 1;
    t->primary_lower = lower; t->primary_upper = upper;
    t->rho_lower = 1000.0f; t->rho_upper = 4000.0f;
    t->q_lower = 10.0f; t->q_upper = 200.0f;
    t->q_mapping = &mapping;
    t->base_primary = base[0]; t->base_rho = base[1]; t->base_q = base[2];
    t->optimizer_step_primary = step[0]; t->optimizer_step_rho = step[1];
    t->optimizer_step_q = step[2];
    t->trial_primary = trial[0]; t->trial_rho = trial[1]; t->trial_q = trial[2];
    t->trial_tau = trial[3];
}

static void bounds_init(struct visco_sh_exact_bounds *b) {
    int status;
    memset(b, 0, sizeof(*b));
    status = visco_sh_exact_bounds_init(b, NX, NY, lower, upper, mask, NULL);
    if (status != 0) die("bounds_init", status);
}

static void filter_init(struct visco_sh_exact_spatfilter *f) {
    float **vs = field();
    int i, j, status;
    memset(f, 0, sizeof(*f));
    for (j = 1; j <= NY; ++j) for (i = 1; i <= NX; ++i) vs[j][i] = 300.0f;
    /* sigma = WD_DAMP Cbar / FC / 4 / DH = 1.2 * 300 / 75 / 4 = 1.2 cells */
    status = visco_sh_exact_spatfilter_begin_stage(f, 3, 1.2f, 1.2f, 75.0f, 1.0f, 1,
            vs, base[1], mask, NX, NY, posx, posy, nxg, nyg);
    if (status != 0) die("spatfilter", status);
    free_matrix(vs, 1, NY, 1, NX);
}

/* Same sequence of calls as the driver. */
static void optimise(char **argv) {
    int new_mode = atoi(argv[0]), lbfgs_on = atoi(argv[1]), filter_on = atoi(argv[2]);
    int scaling_mode = atoi(argv[3]), iterations = atoi(argv[4]);
    struct visco_sh_exact_bounds bounds;
    struct visco_sh_exact_bounds_counts counts;
    struct visco_sh_exact_bounds_search_request search;
    struct visco_sh_exact_bounds_search_result found;
    struct visco_sh_exact_spatfilter filter;
    struct visco_sh_exact_lbfgs lbfgs;
    struct visco_sh_exact_lbfgs_request lr;
    struct visco_sh_exact_lbfgs_report report;
    struct visco_sh_exact_optimizer_boundary boundary;
    struct visco_sh_exact_step_scaling scaling;
    struct visco_sh_exact_trial_state_request t;
    struct visco_sh_exact_line_search_request ls;
    struct visco_sh_exact_line_search_result old;
    char name[1024];
    FILE *bin = NULL;
    int it, i, j, status;

    objective_kind = 0;
    scatter(g_value, base[0]);
    for (j = 1; j <= NY; ++j)
        for (i = 1; i <= NX; ++i) harness_planned[j][i] = base[0][j][i];
    bounds_init(&bounds);
    if (filter_on) filter_init(&filter);
    memset(&lbfgs, 0, sizeof(lbfgs));
    if (lbfgs_on) {
        if ((status = visco_sh_exact_lbfgs_init(&lbfgs, NX, NY, memory)) != 0) die("lbfgs_init", status);
        if ((status = visco_sh_exact_lbfgs_begin_stage(&lbfgs, base[0], base[1], base[2], mask)) != 0)
            die("lbfgs_begin", status);
    }
    if (rank == 0) {
        snprintf(name, sizeof(name), "%s.bin", argv[7]);
        if ((bin = fopen(name, "wb")) == NULL) die("open bin", 0);
    }
    for (it = 1; it <= iterations; ++it) {
        double j0 = model_objective(base[0], grad[0]);
        memset(&report, 0, sizeof(report));
        memset(&counts, 0, sizeof(counts));
        memset(&boundary, 0, sizeof(boundary));
        boundary.nx = NX; boundary.ny = NY;
        boundary.grad_raw_primary = grad[0]; boundary.grad_raw_rho = grad[1];
        boundary.grad_raw_q = grad[2];
        boundary.optimizer_step_primary = step[0]; boundary.optimizer_step_rho = step[1];
        boundary.optimizer_step_q = step[2];
        if (new_mode) {
            if ((status = visco_sh_exact_bounds_block(&bounds, base[0], grad[0], &counts)) != 0)
                die("block", status);
            if (counts.movable == 0) {
                if (rank == 0) fprintf(out, "end %d %s %s\n", it,
                        visco_psv_exact_stage_state_name(VISCO_PSV_EXACT_STAGE_STATIONARY),
                        visco_psv_exact_stop_name(VISCO_PSV_EXACT_STOP_ALL_BLOCKED));
                break;
            }
            if (counts.blocked > 0) boundary.grad_raw_primary = bounds.grad_masked;
        }
        memset(&scaling, 0, sizeof(scaling));
        scaling.scaling_mode = scaling_mode;
        scaling.base_primary = base[0]; scaling.base_rho = base[1]; scaling.base_q = base[2];
        scaling.update_mask = mask;
        scaling.weight_primary = 1.0f;
        status = filter_on
            ? visco_sh_exact_spatfilter_build_step(&filter, &boundary, &scaling, metric,
                                                   work[0], work[1], work[2])
            : visco_sh_exact_build_preconditioned_step(&boundary, &scaling, metric,
                                                       work[0], work[1], work[2]);
        if (status != 0) die("direction", status);
        if (new_mode && (counts.blocked > 0) &&
                (status = visco_sh_exact_bounds_finish_step(&bounds, step[0], mask,
                                                            scaling_mode)) != 0)
            die("finish_step", status);
        if (lbfgs_on) {
            memset(&lr, 0, sizeof(lr));
            lr.nx = NX; lr.ny = NY;
            lr.base_primary = base[0]; lr.base_rho = base[1]; lr.base_q = base[2];
            lr.grad_primary = grad[0]; lr.grad_rho = grad[1]; lr.grad_q = grad[2];
            lr.update_mask = mask; lr.precond = metric; lr.weight_primary = 1.0f;
            lr.step_primary = step[0]; lr.step_rho = step[1]; lr.step_q = step[2];
            if (filter_on) {
                lr.metric_apply = visco_sh_exact_spatfilter_apply;
                lr.metric_context = &filter;
            }
            if (new_mode) lr.blocked = bounds.blocked;
            if ((status = visco_sh_exact_lbfgs_step(&lbfgs, &lr, &report)) != 0)
                die("lbfgs_step", status);
        }
        trial_request(&t);
        memset(&ls, 0, sizeof(ls));
        ls.trial_objective.trial_state = t;
        ls.base_objective = j0;
        ls.initial_alpha = eps;
        ls.scale_factor = scalefac;
        ls.max_retries = stepmax;
        memset(&found, 0, sizeof(found));
        evaluations = 0;
        if (new_mode) {
            ls.trial_objective.project_trial = visco_sh_exact_bounds_project_trial;
            ls.trial_objective.project_context = &bounds;
            search.line_search = ls;
            search.bounds = &bounds;
            search.gradient = grad[0];
            if ((status = step_length_est_sh_visc_exact_bounds(&search, &found)) != 0)
                die("projected search", status);
            if (found.state != VISCO_PSV_EXACT_STAGE_RUNNING) {
                if (rank == 0) fprintf(out, "end %d %s %s\n", it,
                        visco_psv_exact_stage_state_name(found.state),
                        visco_psv_exact_stop_name(found.subcase));
                break;
            }
        } else {
            status = step_length_est_sh_visc_exact(&ls, &old);
            if (status != 0) {
                if (rank == 0) fprintf(out, "end %d ABORT old\n", it);
                break;
            }
            found.alpha = old.selected_alpha;
            found.objective = old.selected_objective;
            found.forwards = old.candidate_count;
        }
        t.alpha = found.alpha;
        if ((status = visco_sh_exact_build_trial_parameter_state(&t)) != 0) die("trial", status);
        if (new_mode && (status = visco_sh_exact_bounds_project_trial(&bounds, &t)) != 0)
            die("project", status);
        if (rank == 0)
            fprintf(out, "iteration %d %a %a %a %a %ld %ld %ld %d %d %d %d %a %a\n", it,
                    (double)found.alpha, j0, found.objective, found.step.gts,
                    counts.blocked, found.step.clamped, found.step.changed, found.forwards,
                    report.action, report.pair, report.pairs_used, report.gamma,
                    report.descent);
        dump(bin, base[0]); dump(bin, grad[0]);
        dump(bin, bounds.blocked); dump(bin, step[0]); dump(bin, trial[0]);
        for (j = 1; j <= NY; ++j)
            for (i = 1; i <= NX; ++i) {
                harness_planned[j][i] = base[0][j][i] - found.alpha * step[0][j][i];
                base[0][j][i] = trial[0][j][i];
                if (trial[1][j][i] != base[1][j][i] || trial[2][j][i] != base[2][j][i])
                    die("density or Q moved", it);
            }
    }
    if (rank == 0) fclose(bin);
}

static void cells(char **argv) {
    struct visco_sh_exact_bounds bounds;
    struct visco_sh_exact_bounds_counts counts;
    struct visco_sh_exact_bounds_step s;
    struct visco_sh_exact_bounds_outside outside;
    struct visco_sh_exact_trial_state_request t;
    float alpha = (float)atof(argv[0]);
    int scaling_mode = atoi(argv[1]), i, j, status;
    long at[2];

    scatter(g_value, base[0]); scatter(g_a, step[0]); scatter(g_b, grad[0]);
    bounds_init(&bounds);
    trial_request(&t);
    t.alpha = alpha;
    if (visco_sh_exact_build_trial_parameter_state(&t) != 0) die("trial", 0);
    if (visco_sh_exact_bounds_count_resets(&t, at) != 0) die("resets", 0);
    fprintf(out, "resets %ld %ld\n", at[0], at[1]);
    if (visco_sh_exact_bounds_project_trial(&bounds, &t) != 0) die("project", 0);
    if (visco_sh_exact_bounds_executed_step(&bounds, &t, grad[0], &s) != 0) die("step", 0);
    fprintf(out, "step %a %ld %ld %d\n", s.gts, s.changed, s.clamped, s.repeated);
    visco_sh_exact_bounds_remember(&bounds, t.trial_primary);
    if (visco_sh_exact_bounds_executed_step(&bounds, &t, grad[0], &s) != 0) die("step", 0);
    fprintf(out, "again %a %ld %ld %d\n", s.gts, s.changed, s.clamped, s.repeated);
    if (visco_sh_exact_bounds_block(&bounds, base[0], grad[0], &counts) != 0) die("block", 0);
    if (visco_sh_exact_bounds_count_at(&bounds, base[0], at) != 0) die("count_at", 0);
    fprintf(out, "counts %ld %ld %ld %ld %ld\n", counts.free_cells, counts.blocked,
            counts.movable, at[0], at[1]);
    if (visco_sh_exact_bounds_check_start(&bounds, base[0], posx, posy, nxg, &outside) != 0)
        die("check_start", 0);
    fprintf(out, "outside %ld %d %d %a\n", outside.count, outside.i, outside.j,
            (double)outside.value);
    status = visco_sh_exact_bounds_finish_step(&bounds, step[0], mask, scaling_mode);
    if (status != 0) die("finish_step", status);
    for (j = 1; j <= NY; ++j)
        for (i = 1; i <= NX; ++i)
            fprintf(out, "cell %a %d %a %a\n", (double)trial[0][j][i],
                    (int)bounds.blocked[j][i], (double)bounds.grad_masked[j][i],
                    (double)step[0][j][i]);
}

static void search_only(char **argv) {
    struct visco_sh_exact_bounds bounds;
    struct visco_sh_exact_bounds_search_request search;
    struct visco_sh_exact_bounds_search_result r;
    struct visco_sh_exact_line_search_result old;
    int k, status, new_mode = atoi(argv[8]);

    objective_kind = 1;
    scatter(g_value, base[0]); scatter(g_a, step[0]); scatter(g_b, grad[0]);
    bounds_init(&bounds);
    memset(&search, 0, sizeof(search));
    trial_request(&search.line_search.trial_objective.trial_state);
    search.line_search.base_objective = 1.0;
    search.line_search.initial_alpha = (float)atof(argv[0]);
    search.line_search.scale_factor = (float)atof(argv[1]);
    search.line_search.max_retries = atoi(argv[2]);
    for (k = 0; k < 5; ++k) script[k] = atof(argv[3 + k]);
    search.bounds = &bounds;
    search.gradient = grad[0];
    if (!new_mode) {
        status = step_length_est_sh_visc_exact(&search.line_search, &old);
        if (status != 0) { fprintf(out, "old_status %d\n", status); return; }
        fprintf(out, "old %a %a %d %d\n", (double)old.selected_alpha, old.selected_objective,
                old.candidate_count, old.bracketed);
        return;
    }
    search.line_search.trial_objective.project_trial = visco_sh_exact_bounds_project_trial;
    search.line_search.trial_objective.project_context = &bounds;
    status = step_length_est_sh_visc_exact_bounds(&search, &r);
    if (status != 0) die("projected search", status);
    fprintf(out, "result %s %s %a %a %a %d %d %d %d %ld %ld\n",
            visco_psv_exact_stage_state_name(r.state), visco_psv_exact_stop_name(r.subcase),
            (double)r.alpha, r.objective, r.step.gts, r.trials, r.forwards, r.bracketed,
            r.parabola_selected, r.step.changed, r.step.clamped);
}

/* A u and A v of the unnormalised direction operator with fixed blocked
 * cells: A = B M^(1/2) S M^(1/2) B, from work field and finish_step. */
static void apply_operator(struct visco_sh_exact_bounds *b,
        struct visco_sh_exact_spatfilter *f, int filter_on, const float *g, const char *tag) {
    struct visco_sh_exact_optimizer_boundary boundary;
    struct visco_sh_exact_step_scaling scaling;
    int i, j, status;

    memset(&boundary, 0, sizeof(boundary));
    memset(&scaling, 0, sizeof(scaling));
    scatter(g, grad[0]);
    for (j = 1; j <= NY; ++j)
        for (i = 1; i <= NX; ++i)
            b->grad_masked[j][i] = (b->blocked[j][i] == 1.0f) ? 0.0f : grad[0][j][i];
    boundary.nx = NX; boundary.ny = NY;
    boundary.grad_raw_primary = b->grad_masked; boundary.grad_raw_rho = grad[1];
    boundary.grad_raw_q = grad[2];
    boundary.optimizer_step_primary = step[0]; boundary.optimizer_step_rho = step[1];
    boundary.optimizer_step_q = step[2];
    scaling.scaling_mode = 1;
    scaling.base_primary = base[1]; scaling.base_rho = base[1]; scaling.base_q = base[2];
    scaling.update_mask = mask;
    scaling.weight_primary = 1.0f;
    status = filter_on
        ? visco_sh_exact_spatfilter_build_step(f, &boundary, &scaling, metric, work[0], work[1], work[2])
        : visco_sh_exact_build_preconditioned_step(&boundary, &scaling, metric, work[0], work[1], work[2]);
    if (status != 0) die("direction", status);
    if ((status = visco_sh_exact_bounds_finish_step(b, step[0], mask, 1)) != 0) die("finish", status);
    for (j = 1; j <= NY; ++j)
        for (i = 1; i <= NX; ++i)
            fprintf(out, "%s %a %a\n", tag, (double)work[0][j][i], (double)step[0][j][i]);
}

static void symmetry(char **argv) {
    struct visco_sh_exact_bounds bounds;
    struct visco_sh_exact_spatfilter filter;
    int filter_on = atoi(argv[0]);

    bounds_init(&bounds);
    scatter(g_value, bounds.blocked);
    if (filter_on) filter_init(&filter);
    apply_operator(&bounds, &filter, filter_on, g_a, "u");
    apply_operator(&bounds, &filter, filter_on, g_b, "v");
}

int main(int argc, char **argv) {
    char *options[8];
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    MYID = MYID_SHOT = rank;
    FP = stderr;
    if (argc < 5) die("arguments", argc);
    if (strcmp(argv[1], "opt") == 0) {
        if (argc != 11) die("arguments of opt", argc);
        px = atoi(argv[9]); py = atoi(argv[10]);
    }
    if (px * py != ranks) die("ranks", ranks);
    read_case(argv[2]);
    allocate();
    if (rank == 0 && (out = fopen(argv[3], "w")) == NULL) die("open out", 0);
    if (strcmp(argv[1], "opt") == 0) {
        memcpy(options, argv + 4, 7 * sizeof(char *));
        options[7] = argv[3];
        optimise(options);
    } else if (strcmp(argv[1], "cells") == 0) cells(argv + 4);
    else if (strcmp(argv[1], "search") == 0) search_only(argv + 4);
    else if (strcmp(argv[1], "symm") == 0) symmetry(argv + 4);
    else die("operation", 0);
    if (rank == 0) fclose(out);
    MPI_Finalize();
    return 0;
}
