/* PSV-OPT-WERKZEUGE-01: pure helpers of the exact visco-PSV optimizer tools
 * (docs/psv_opt_werkzeuge_01.md).  No MPI, no DENISE globals, no err(). */
#include <math.h>
#include <string.h>
#include "visco_psv_exact_opt_tools.h"

/* f + (1 - f) sin^2(pi z / (2 L)) for 0 <= z < L, 1 for z >= L (double),
 * the ramp of src/SH/visco_sh_exact_precond_topo.c. */
static double topo_ramp(double z, double length, double floor_value){
    const double pi = 3.14159265358979323846;
    double s;
    if(z >= length) return 1.0;
    s = sin(pi * z / (2.0 * length));
    return floor_value + (1.0 - floor_value) * s * s;
}

float visco_psv_exact_topo_weight(double z, double length, double floor_value,
                                  double exponent, double clip){
    float taper, gain;
    if(!isfinite(z) || z < 0.0 || !isfinite(length) || !(length > 0.0) ||
       !isfinite(floor_value) || !(floor_value > 0.0) || !(floor_value < 1.0) ||
       !isfinite(exponent) || exponent < 0.0) return -1.0f;
    if(exponent > 0.0 && (!isfinite(clip) || clip < length)) return -1.0f;
    taper = (float)topo_ramp(z, length, floor_value);
    if(exponent == 0.0) return taper;
    /* SH stores T and G as float fields and multiplies them in double */
    gain = (z <= length) ? 1.0f
         : (float)pow(((z < clip) ? z : clip) / length, exponent);
    return (float)((double)taper * (double)gain);
}

float visco_psv_exact_receiver_line_term(int gi, int gj, double x_min,
                                         double x_max){
    double x = (double)gi, z = (double)gj;
    return (float)(asinh((x_max - x) / z) - asinh((x_min - x) / z));
}

int visco_psv_exact_ls_parabola_vertex(double x0, double f0, double x1,
                                       double f1, double x2, double f2,
                                       double *vertex){
    double d01, d12, curvature, numerator, denominator, v, tol;
    if(!vertex || !isfinite(x0) || !isfinite(x1) || !isfinite(x2) ||
       !isfinite(f0) || !isfinite(f1) || !isfinite(f2) ||
       !(x0 < x1) || !(x1 < x2)) return 0;
    d01 = (f1 - f0) / (x1 - x0);
    d12 = (f2 - f1) / (x2 - x1);
    curvature = (d12 - d01) / (x2 - x0);
    if(!isfinite(curvature) || !(curvature > 0.0)) return 0;
    numerator = (x1 - x0) * (x1 - x0) * (f1 - f2) -
                (x1 - x2) * (x1 - x2) * (f1 - f0);
    denominator = (x1 - x0) * (f1 - f2) - (x1 - x2) * (f1 - f0);
    if(!isfinite(numerator) || !isfinite(denominator) || denominator == 0.0)
        return 0;
    /* rounded to binary32 like every other trial step (EPS_SCALE / 2^k):
     * the objective is not bitwise across decompositions in y (residual
     * sum order), and the rounding keeps the vertex step the same there */
    v = (double)(float)(x1 - 0.5 * numerator / denominator);
    tol = 1e-6 * fabs(x1);
    if(!isfinite(v) || !(v > x0) || !(v < x2) || fabs(v - x0) <= tol ||
       fabs(v - x1) <= tol || fabs(v - x2) <= tol) return 0;
    *vertex = v;
    return 1;
}

void visco_psv_exact_ls_parabola_begin(struct visco_psv_exact_ls_parabola *s,
                                       double j0, double factor){
    if(!s) return;
    memset(s, 0, sizeof(*s));
    s->j0 = j0;
    s->factor = factor;
    s->phase = VISCO_PSV_EXACT_LS_PHASE_BACKTRACK;
    s->best = -1;
    s->vertex_index = -1;
}

int visco_psv_exact_ls_parabola_vertex_trial(
        const struct visco_psv_exact_ls_parabola *s){
    if(!s || s->vertex_index < 0 || s->vertex_index >= s->count) return 0;
    return s->vertex_index + 1;
}

static int ls_end(struct visco_psv_exact_ls_parabola *s){
    s->phase = VISCO_PSV_EXACT_LS_PHASE_DONE;
    return 0;
}

int visco_psv_exact_ls_parabola_next(struct visco_psv_exact_ls_parabola *s,
                                     double alpha, int evaluated,
                                     double objective, int accepted,
                                     double *next_alpha){
    int n;
    double v;
    if(!s || !next_alpha) return 0;
    if(s->phase == VISCO_PSV_EXACT_LS_PHASE_DONE) return 0;
    if(s->count >= VISCO_PSV_EXACT_LS_PARABOLA_MAX) return ls_end(s);
    evaluated = evaluated && isfinite(objective);
    accepted = accepted && evaluated;
    n = s->count++;
    s->alpha[n] = alpha;
    s->objective[n] = evaluated ? objective : 0.0;
    s->evaluated[n] = evaluated;
    s->accepted[n] = accepted;
    if(accepted && (s->best < 0 || objective < s->objective[s->best]))
        s->best = n;

    switch(s->phase){
    case VISCO_PSV_EXACT_LS_PHASE_BACKTRACK:
        if(!accepted){
            *next_alpha = alpha / s->factor;
            return 1;
        }
        if(n == 0){
            s->phase = VISCO_PSV_EXACT_LS_PHASE_ENLARGE;
            *next_alpha = alpha * s->factor;
            return 1;
        }
        if(s->evaluated[n-1] &&
           visco_psv_exact_ls_parabola_vertex(0.0, s->j0, alpha, objective,
                   s->alpha[n-1], s->objective[n-1], &v)){
            s->phase = VISCO_PSV_EXACT_LS_PHASE_PARABOLA;
            s->vertex_index = n + 1;
            *next_alpha = v;
            return 1;
        }
        return ls_end(s);
    case VISCO_PSV_EXACT_LS_PHASE_ENLARGE:
        if(accepted && s->best == n){
            *next_alpha = alpha * s->factor;
            return 1;
        }
        if(evaluated && s->best >= 0){
            int b = s->best;
            double x0 = (b == 0) ? 0.0 : s->alpha[b-1];
            double f0 = (b == 0) ? s->j0 : s->objective[b-1];
            if((b == 0 || s->evaluated[b-1]) &&
               visco_psv_exact_ls_parabola_vertex(x0, f0, s->alpha[b],
                       s->objective[b], alpha, objective, &v)){
                s->phase = VISCO_PSV_EXACT_LS_PHASE_PARABOLA;
                s->vertex_index = n + 1;
                *next_alpha = v;
                return 1;
            }
        }
        return ls_end(s);
    default:
        return ls_end(s);
    }
}
