/* SH-SPATFILTER-01 harness for check P6 (contract section 4, E5): the
 * L-BFGS initial metric with an operator callback. One rank, a 6 x 5 grid,
 * a quadratic model problem g = A (m - m*) with diagonal A, one stored pair.
 *
 * Usage: harness <variant>
 *   0  metric_apply NULL (H0 = D, the unchanged path)
 *   1  identity callback (H0 = D^(1/2) I D^(1/2) = D, Euclidean descent test)
 *   2  callback returns -1e6 v from its fourth call on, i.e. after the three
 *      class calls of y.H0 y (y.H0 y stays
 *      positive, the initial-metric part of r turns into a strong ascent
 *      direction; the Euclidean test must fall back)
 *   3  callback reports failure
 *   4  dense symmetric positive semidefinite S (30 x 30, S = B^T B / 30),
 *      class weights 1 / 0.7 / 1.3 and two cells outside the mask, checked
 *      against an independent two-loop reference (review note B2)
 * Output (text): status action pairs descent sigma0 sigma1 sigma2, then
 * the three step fields and the three gradient fields of the second call,
 * one value per line (class outer, J, I inner), then the mask. Variant 4
 * adds the token EXTRA, gamma, kappa, the base model and gradient of the
 * first call, the base model of the second call, P, the weights and S.
 */
#include "fd.h"

#define NX 6
#define NY 5

void err(char err_text[]) {
    fprintf(stderr, "unexpected err(): %s\n", err_text);
    exit(91);
}

static int calls = 0;

static int identity(void *context, double *field) {
    (void)context; (void)field;
    ++calls;
    return 0;
}

static int flip_second(void *context, double *field) {
    int k;
    (void)context;
    ++calls;
    if (calls >= 4)
        for (k = 0; k < NX * NY; ++k) field[k] = -1.0e6 * field[k];
    return 0;
}

static double dense_s[NX * NY][NX * NY];

static void build_dense_s(void) {
    static double b[NX * NY][NX * NY];
    int a, k, l;
    for (a = 0; a < NX * NY; ++a)
        for (k = 0; k < NX * NY; ++k)
            b[a][k] = sin(0.37 * (double)(a + 1) * (double)(k + 2) + 0.11 * (double)a)
                      + ((a == k) ? 0.5 : 0.0);
    for (k = 0; k < NX * NY; ++k)
        for (l = 0; l < NX * NY; ++l) {
            double s = 0.0;
            for (a = 0; a < NX * NY; ++a) s += b[a][k] * b[a][l];
            dense_s[k][l] = s / (double)(NX * NY);
        }
}

static int dense(void *context, double *field) {
    double out[NX * NY];
    int k, l;
    (void)context;
    ++calls;
    for (k = 0; k < NX * NY; ++k) {
        double s = 0.0;
        for (l = 0; l < NX * NY; ++l) s += dense_s[k][l] * field[l];
        out[k] = s;
    }
    for (k = 0; k < NX * NY; ++k) field[k] = out[k];
    return 0;
}

static void print_field(float **f) {
    int i, j;
    for (j = 1; j <= NY; ++j)
        for (i = 1; i <= NX; ++i) printf("%.9g\n", f[j][i]);
}

static int failing(void *context, double *field) {
    (void)context; (void)field;
    return 7;
}

static float **field(float value) {
    float **m = (float **)malloc((size_t)(NY + 2) * sizeof(*m));
    int i, j;
    for (j = 0; j < NY + 2; ++j) {
        m[j] = (float *)malloc((size_t)(NX + 2) * sizeof(float));
        for (i = 0; i < NX + 2; ++i) m[j][i] = value;
    }
    return m;
}

int main(int argc, char **argv) {
    struct visco_sh_exact_lbfgs l;
    struct visco_sh_exact_lbfgs_request r;
    struct visco_sh_exact_lbfgs_report rep;
    float **base[3], **grad[3], **step[3], **mask, **precond;
    float **first_base[3], **first_grad[3];
    float weight[3] = {1.0f, 1.0f, 1.0f};
    static const float scale[3] = {2000.0f, 1800.0f, 60.0f};
    static const float curv[3] = {3.0e-9f, 5.0e-9f, 4.0e-6f};
    int variant, it, c, i, j, status = 0;

    MPI_Init(&argc, &argv);
    if (argc != 2) return 2;
    variant = atoi(argv[1]);
    for (c = 0; c < 3; ++c) {
        base[c] = field(scale[c]);
        grad[c] = field(0.0f);
        step[c] = field(0.0f);
        first_base[c] = field(0.0f);
        first_grad[c] = field(0.0f);
    }
    if (variant == 4) {
        build_dense_s();
        weight[1] = 0.7f;
        weight[2] = 1.3f;
    }
    mask = field(1.0f);
    precond = field(1.0f);
    for (j = 1; j <= NY; ++j)
        for (i = 1; i <= NX; ++i) {
            mask[j][i] = ((i == 1 && j == 1) || (variant == 4 && i == 4 && j == 3)) ? 0.0f : 1.0f;
            precond[j][i] = 0.5f + 0.1f * (float)((i + 2 * j) % 5);
        }
    if (visco_sh_exact_lbfgs_init(&l, NX, NY, 3) != 0) return 3;
    if (visco_sh_exact_lbfgs_begin_stage(&l, base[0], base[1], base[2], mask) != 0) return 4;
    for (it = 0; it < 2; ++it) {
        for (c = 0; c < 3; ++c)
            for (j = 1; j <= NY; ++j)
                for (i = 1; i <= NX; ++i) {
                    float target = scale[c] * (1.0f + 0.01f * (float)((3 * i + j + c) % 7 - 3));
                    float a = curv[c] * (1.0f + 0.3f * (float)((i * j + c) % 4));
                    grad[c][j][i] = a * (base[c][j][i] - target);
                    /* fallback step: -precond * grad, scaled to a model change */
                    step[c][j][i] = -precond[j][i] * grad[c][j][i] / curv[c] * 0.4f;
                }
        memset(&r, 0, sizeof(r));
        r.nx = NX; r.ny = NY;
        r.base_primary = base[0]; r.base_rho = base[1]; r.base_q = base[2];
        r.grad_primary = grad[0]; r.grad_rho = grad[1]; r.grad_q = grad[2];
        r.update_mask = mask; r.precond = precond;
        r.weight_primary = weight[0]; r.weight_rho = weight[1]; r.weight_q = weight[2];
        r.step_primary = step[0]; r.step_rho = step[1]; r.step_q = step[2];
        if (it == 1 && variant > 0) {
            r.metric_apply = variant == 1 ? identity : variant == 2 ? flip_second
                           : variant == 4 ? dense : failing;
            r.metric_context = NULL;
        }
        memset(&rep, 0, sizeof(rep));
        status = visco_sh_exact_lbfgs_step(&l, &r, &rep);
        if (status != 0 || it == 1) break;
        for (c = 0; c < 3; ++c)
            for (j = 1; j <= NY; ++j)
                for (i = 1; i <= NX; ++i) {
                    first_base[c][j][i] = base[c][j][i];
                    first_grad[c][j][i] = grad[c][j][i];
                    base[c][j][i] += step[c][j][i];
                }
    }
    printf("%d %d %d %.17g %.17g %.17g %.17g\n", status, rep.action, rep.pairs_used,
           rep.descent, rep.sigma[0], rep.sigma[1], rep.sigma[2]);
    for (c = 0; c < 3; ++c)
        for (j = 1; j <= NY; ++j)
            for (i = 1; i <= NX; ++i) printf("%.9g\n", step[c][j][i]);
    for (c = 0; c < 3; ++c)
        for (j = 1; j <= NY; ++j)
            for (i = 1; i <= NX; ++i) printf("%.9g\n", grad[c][j][i]);
    for (j = 1; j <= NY; ++j)
        for (i = 1; i <= NX; ++i) printf("%.9g\n", mask[j][i]);
    if (variant == 4) {
        int k, m;
        printf("EXTRA\n%.17g\n%.17g\n", rep.gamma, rep.kappa);
        for (c = 0; c < 3; ++c) print_field(first_base[c]);
        for (c = 0; c < 3; ++c) print_field(first_grad[c]);
        for (c = 0; c < 3; ++c) print_field(base[c]);
        print_field(precond);
        for (c = 0; c < 3; ++c) printf("%.9g\n", weight[c]);
        for (k = 0; k < NX * NY; ++k)
            for (m = 0; m < NX * NY; ++m) printf("%.17g\n", dense_s[k][m]);
    }
    visco_sh_exact_lbfgs_free(&l);
    MPI_Finalize();
    return 0;
}
