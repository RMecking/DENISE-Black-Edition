/* SH-CUDA-01: exact viscoelastic SH on one CUDA device
 * (docs/sh_cuda_01_contract.md, include/denise_cuda_sh.h).
 *
 * Forward: binary32 cell kernels in the operation order of update_v_PML_SH,
 * surface_elastic_SH_*, update_s_visc_PML_SH and seismo_ssg (one process,
 * BOUNDARY 0, so the halo exchanges are identities).
 * Reverse: the K-7 step of visco_sh_full_state_adjoint_step.c with its double
 * cell arithmetic; the float scatter of the spatial transposes becomes a
 * gather that adds the same contributions to each target in the CPU order
 * (source cells row by row, column by column), followed by +0.0f.
 * Material sums run per cell over time in double, as on the CPU.
 * Built with --fmad=false (no contraction), IEEE division and sqrt. */

#include <cuda_runtime.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "denise_cuda_sh.h"

#define DSH_BX 32
#define DSH_BY 8

static char g_error[1024];

static int fail(const char *format, ...) {
    va_list args;
    va_start(args, format);
    vsnprintf(g_error, sizeof(g_error), format, args);
    va_end(args);
    return -1;
}

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) \
    return fail("%s: %s (%s:%d)", #call, cudaGetErrorString(e_), __FILE__, __LINE__); } while (0)

extern "C" const char *dsh_last_error(void) { return g_error; }

/* ------------------------------------------------------------------ grid */

struct Grid {
    int nx, ny, h, L, fw, fs, nt, nrec, nsrc;
    int P;            /* field pitch nx + 2h + 2 */
    size_t F;         /* field floats */
    size_t N;         /* owned cells */
    float dt, dh, dhi, dthalbe;
};

__device__ __forceinline__ size_t fidx(const Grid &g, int j, int i) {
    return (size_t)(j + g.h) * g.P + (size_t)(i + g.h);
}
__device__ __forceinline__ size_t oidx(const Grid &g, int j, int i) {
    return (size_t)(j - 1) * g.nx + (size_t)(i - 1);
}

/* state buffer: vz, sxz, syz (F each), r, q (F*L each), psi_sxz_x, psi_vzx
 * (ny*2fw each), psi_syz_y, psi_vzy (2fw*nx each) */
struct State {
    float *vz, *sxz, *syz, *r, *q, *psi_sxz_x, *psi_vzx, *psi_syz_y, *psi_vzy;
};

static size_t state_floats(const Grid &g) {
    return 3 * g.F + 2 * g.F * (size_t)g.L + 4 * (size_t)g.fw * ((size_t)g.nx + g.ny);
}

static State state_at(const Grid &g, float *base) {
    State s;
    size_t px = (size_t)g.ny * 2 * g.fw, py = (size_t)2 * g.fw * g.nx;
    s.vz = base;
    s.sxz = s.vz + g.F;
    s.syz = s.sxz + g.F;
    s.r = s.syz + g.F;
    s.q = s.r + g.F * g.L;
    s.psi_sxz_x = s.q + g.F * g.L;
    s.psi_vzx = s.psi_sxz_x + px;
    s.psi_syz_y = s.psi_vzx + px;
    s.psi_vzy = s.psi_syz_y + py;
    return s;
}

struct Mat {   /* owned layouts */
    const float *rhoi, *fipjp, *f, *dip, *d;
};

struct Prof {  /* forward CPML profiles, element a - 1 */
    const float *K_x, *a_x, *b_x, *K_x_half, *a_x_half, *b_x_half;
    const float *K_y, *a_y, *b_y, *K_y_half, *a_y_half, *b_y_half;
};

__constant__ float c_hc[DSH_MAX_HALF_ORDER + 1];
__constant__ float c_bip[64], c_bjm[64], c_cip[64], c_cjm[64];
__constant__ double c_ax[64], c_ay[64];

/* ------------------------------------------------------- forward kernels */

template <int H>
__global__ void k_fwd_velocity(Grid g, State s, Mat m, Prof p, float *qsum) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > g.nx || j > g.ny) return;
    size_t o = fidx(g, j, i);
    const float *sxz = s.sxz, *syz = s.syz;
    float sxz_x, syz_y;
    int k, h1;

    sxz_x = c_hc[1] * (sxz[o] - sxz[o - 1]);
    syz_y = c_hc[1] * (syz[o] - syz[o - g.P]);
#pragma unroll
    for (k = 2; k <= H; ++k) {
        sxz_x = sxz_x + c_hc[k] * (sxz[o + (k - 1)] - sxz[o - k]);
        syz_y = syz_y + c_hc[k] * (syz[o + (size_t)(k - 1) * g.P] - syz[o - (size_t)k * g.P]);
    }
    if (g.fw > 0) {
        if (i <= g.fw) {
            float *ps = &s.psi_sxz_x[(size_t)(j - 1) * 2 * g.fw + (i - 1)];
            *ps = p.b_x[i - 1] * *ps + p.a_x[i - 1] * sxz_x;
            sxz_x = sxz_x / p.K_x[i - 1] + *ps;
        }
        if (i >= g.nx - g.fw + 1) {
            h1 = i - g.nx + 2 * g.fw;
            float *ps = &s.psi_sxz_x[(size_t)(j - 1) * 2 * g.fw + (h1 - 1)];
            *ps = p.b_x[h1 - 1] * *ps + p.a_x[h1 - 1] * sxz_x;
            sxz_x = sxz_x / p.K_x[h1 - 1] + *ps;
        }
        if (!g.fs && j <= g.fw) {
            float *ps = &s.psi_syz_y[(size_t)(j - 1) * g.nx + (i - 1)];
            *ps = p.b_y[j - 1] * *ps + p.a_y[j - 1] * syz_y;
            syz_y = syz_y / p.K_y[j - 1] + *ps;
        }
        if (j >= g.ny - g.fw + 1) {
            h1 = j - g.ny + 2 * g.fw;
            float *ps = &s.psi_syz_y[(size_t)(h1 - 1) * g.nx + (i - 1)];
            *ps = p.b_y[h1 - 1] * *ps + p.a_y[h1 - 1] * syz_y;
            syz_y = syz_y / p.K_y[h1 - 1] + *ps;
        }
    }
    if (qsum) qsum[oidx(g, j, i)] = sxz_x + syz_y;
    s.vz[o] += g.dt * m.rhoi[oidx(g, j, i)] * (sxz_x + syz_y) / g.dh;
}

__global__ void k_fwd_source(Grid g, State s, const int *sx, const int *sy,
                             const int *type, const float *signals, int n) {
    int l;
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (l = 0; l < g.nsrc; ++l)
        if (type[l] == 1)
            s.vz[fidx(g, sy[l], sx[l])] += signals[(size_t)l * g.nt + (n - 1)];
}

__global__ void k_fwd_surface_v(Grid g, State s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1, k;
    if (i > g.nx) return;
    for (k = 1; k <= g.h; ++k) s.vz[fidx(g, 1 - k, i)] = s.vz[fidx(g, k, i)];
}

template <int H>
__global__ void k_fwd_stress(Grid g, State s, Mat m, Prof p, float *strain_x, float *strain_y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > g.nx || j > g.ny) return;
    size_t o = fidx(g, j, i), w = oidx(g, j, i);
    const float *vz = s.vz;
    float vzx, vzy, sumr, sumq;
    int k, l, h1;

    vzx = c_hc[1] * (vz[o + 1] - vz[o]);
    vzy = c_hc[1] * (vz[o + g.P] - vz[o]);
#pragma unroll
    for (k = 2; k <= H; ++k) {
        vzx = vzx + c_hc[k] * (vz[o + k] - vz[o - (k - 1)]);
        vzy = vzy + c_hc[k] * (vz[o + (size_t)k * g.P] - vz[o - (size_t)(k - 1) * g.P]);
    }
    vzx = vzx * g.dhi;
    vzy = vzy * g.dhi;
    if (g.fw > 0) {
        if (i <= g.fw) {
            float *ps = &s.psi_vzx[(size_t)(j - 1) * 2 * g.fw + (i - 1)];
            *ps = p.b_x_half[i - 1] * *ps + p.a_x_half[i - 1] * vzx;
            vzx = vzx / p.K_x_half[i - 1] + *ps;
        }
        if (i >= g.nx - g.fw + 1) {
            h1 = i - g.nx + 2 * g.fw;
            float *ps = &s.psi_vzx[(size_t)(j - 1) * 2 * g.fw + (h1 - 1)];
            *ps = p.b_x_half[h1 - 1] * *ps + p.a_x_half[h1 - 1] * vzx;
            vzx = vzx / p.K_x_half[h1 - 1] + *ps;
        }
        if (!g.fs && j <= g.fw) {
            float *ps = &s.psi_vzy[(size_t)(j - 1) * g.nx + (i - 1)];
            *ps = p.b_y[j - 1] * *ps + p.a_y[j - 1] * vzy;
            vzy = vzy / p.K_y[j - 1] + *ps;
        }
        if (j >= g.ny - g.fw + 1) {
            h1 = j - g.ny + 2 * g.fw;
            float *ps = &s.psi_vzy[(size_t)(h1 - 1) * g.nx + (i - 1)];
            *ps = p.b_y_half[h1 - 1] * *ps + p.a_y_half[h1 - 1] * vzy;
            vzy = vzy / p.K_y_half[h1 - 1] + *ps;
        }
    }
    if (strain_x) {
        strain_x[w] = vzx;
        strain_y[w] = vzy;
    }
    float *r = &s.r[o * g.L], *q = &s.q[o * g.L];
    const float *dip = &m.dip[w * g.L], *d = &m.d[w * g.L];
    sumr = 0.0f;
    sumq = 0.0f;
    for (l = 0; l < g.L; ++l) {
        sumr += r[l];
        sumq += q[l];
    }
    s.sxz[o] += (m.fipjp[w] * vzx) + (g.dthalbe * sumr);
    s.syz[o] += (m.f[w] * vzy) + (g.dthalbe * sumq);
    sumr = 0.0f;
    sumq = 0.0f;
    for (l = 0; l < g.L; ++l) {
        r[l] = c_bip[l] * (r[l] * c_cip[l] - (dip[l] * vzx));
        q[l] = c_bjm[l] * (q[l] * c_cjm[l] - (d[l] * vzy));
        sumr += r[l];
        sumq += q[l];
    }
    s.sxz[o] += (g.dthalbe * sumr);
    s.syz[o] += (g.dthalbe * sumq);
}

__global__ void k_fwd_surface_s(Grid g, State s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1, k;
    if (i > g.nx) return;
    s.syz[fidx(g, 0, i)] = 0.0f;
    for (k = 1; k < g.h; ++k) s.syz[fidx(g, -k, i)] = -s.syz[fidx(g, k, i)];
}

__global__ void k_fwd_energy(Grid g, State s, float *energy) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > g.nx || j > g.ny) return;
    float value = s.vz[fidx(g, j, i)];
    energy[oidx(g, j, i)] += value * value;
}

__global__ void k_fwd_seismo(Grid g, State s, const int *rx, const int *ry,
                             float *traces, float *probe, int n) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < g.nrec) traces[(size_t)k * g.nt + (n - 1)] = s.vz[fidx(g, ry[k], rx[k])];
    if (k == 0 && probe) probe[n - 1] = s.vz[fidx(g, g.ny / 2, g.nx / 2)];
}

/* ------------------------------------------------------- reverse kernels */

struct Axis { const int *active, *aux; const double *K, *a, *b; };

struct Rev {
    const double *coef;
    Axis sx, sy, vx, vy;
    double *g_rhoi, *g_mu_x, *g_mu_y, *g_tau_x, *g_tau_y;
    double *r0, *r1;      /* owned: spatial-transpose cotangents of the block */
    int *flags;
};

__device__ __forceinline__ void flag(const Rev &v, int bit) { atomicOr(v.flags, 1 << bit); }

/* receiver transpose: one thread per distinct receiver cell */
__global__ void k_rev_receivers(Grid g, State cur, const int *cx, const int *cy,
                                const int *start, const int *group,
                                const double *bar, int ncells, Rev v) {
    int c = blockIdx.x * blockDim.x + threadIdx.x, m;
    if (c >= ncells) return;
    size_t o = fidx(g, cy[c], cx[c]);
    double value = cur.vz[o];
    for (m = start[c]; m < start[c + 1]; ++m) {
        double b = bar[group[m]];
        if (!isfinite(b)) flag(v, 2);
        value += b;
    }
    cur.vz[o] = (float)value;
}

__global__ void k_rev_surface_s(Grid g, State cur) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1, k;
    if (i > g.nx) return;
    cur.syz[fidx(g, 0, i)] = 0.0f;
    for (k = 1; k < g.h; ++k) {
        cur.syz[fidx(g, k, i)] -= cur.syz[fidx(g, -k, i)];
        cur.syz[fidx(g, -k, i)] = 0.0f;
    }
}

/* psi copies and the stress copy of the full range rows -h..ny+h+1,
 * columns 1-h..nx+h (copy_field in the CPU step) */
__global__ void k_rev_copy_stress(Grid g, State cur, State prev) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1 - g.h;
    int j = blockIdx.y * blockDim.y + threadIdx.y - g.h;
    if (i > g.nx + g.h || j > g.ny + g.h + 1) return;
    size_t o = fidx(g, j, i);
    prev.sxz[o] = cur.sxz[o];
    prev.syz[o] = cur.syz[o];
}

__global__ void k_rev_copy_psi(Grid g, State cur, State prev) {
    size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t px = (size_t)g.ny * 2 * g.fw, py = (size_t)2 * g.fw * g.nx;
    if (k < px) {
        prev.psi_sxz_x[k] = cur.psi_sxz_x[k];
        prev.psi_vzx[k] = cur.psi_vzx[k];
    }
    if (k < py) {
        prev.psi_syz_y[k] = cur.psi_syz_y[k];
        prev.psi_vzy[k] = cur.psi_vzy[k];
    }
}

/* capture_material_stress_cotangents + stress_block_cells, owned cells */
__global__ void k_rev_stress(Grid g, State cur, State prev, Mat m, Rev v,
                             const float *strain_x, const float *strain_y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > g.nx || j > g.ny) return;
    size_t o = fidx(g, j, i), w = oidx(g, j, i);
    int L = g.L, l;
    double dt = g.dt, half_dt = 0.5 * dt;
    const double *coef = v.coef + w * (size_t)(4 + 4 * L);
    const float *rx = &cur.r[o * L], *qy = &cur.q[o * L];
    double s, strain, t, tau_v, mod_v;

    /* material capture (x branch, then y branch) */
    {
        float sx = strain_x[w], sy = strain_y[w];
        if (!isfinite(sx) || !isfinite(sy)) flag(v, 4);
        s = cur.sxz[o];
        strain = sx;
        tau_v = coef[0] * s;
        mod_v = coef[1] * s;
        for (l = 0; l < L; ++l) {
            t = (double)rx[l] + half_dt * s;
            tau_v += coef[4 + l] * t;
            mod_v += coef[4 + L + l] * t;
        }
        v.g_tau_x[w] += 0.0 + strain * tau_v;
        v.g_mu_x[w] += 0.0 + strain * mod_v;
        s = cur.syz[o];
        strain = sy;
        tau_v = coef[2] * s;
        mod_v = coef[3] * s;
        for (l = 0; l < L; ++l) {
            t = (double)qy[l] + half_dt * s;
            tau_v += coef[4 + 2 * L + l] * t;
            mod_v += coef[4 + 3 * L + l] * t;
        }
        v.g_tau_y[w] += 0.0 + strain * tau_v;
        v.g_mu_y[w] += 0.0 + strain * mod_v;
    }

    /* stress block */
    double s0 = cur.sxz[o], s1 = cur.syz[o];
    double v0 = m.fipjp[w], v1 = m.f[w];
    double mm, c, e0, e1, tp, r0, r1;
    int bad = 0;
    const float *px = &m.dip[w * L], *qp = &m.d[w * L];
    float *prx = &prev.r[o * L], *pqy = &prev.q[o * L];
    if (!isfinite(s0) || !isfinite(v0) || !isfinite(s1) || !isfinite(v1)) bad = 1;
    v0 = v0 * s0;
    for (l = 0; l < L; ++l) {
        mm = rx[l];
        c = -(double)c_bip[l] * px[l];
        if (!isfinite(mm) || !isfinite(c)) bad = 1;
        t = mm + half_dt * s0;
        prx[l] = (float)(0.0 + (c_ax[l] * t + half_dt * s0));
        v0 += c * t;
        bad |= !isfinite(t);
    }
    e0 = 0.0 + v0;
    v1 = v1 * s1;
    for (l = 0; l < L; ++l) {
        mm = qy[l];
        c = -(double)c_bjm[l] * qp[l];
        if (!isfinite(mm) || !isfinite(c)) bad = 1;
        t = mm + half_dt * s1;
        pqy[l] = (float)(0.0 + (c_ay[l] * t + half_dt * s1));
        v1 += c * t;
        bad |= !isfinite(t);
    }
    e1 = 0.0 + v1;
    if (!isfinite(e0) || !isfinite(e1)) bad = 1;
    if (v.sx.active[i]) {
        size_t a = (size_t)(j - 1) * 2 * g.fw + (v.sx.aux[i] - 1);
        tp = (double)cur.psi_vzx[a];
        if (!isfinite(tp)) bad = 1;
        tp = tp + e0;
        prev.psi_vzx[a] = (float)(0.0 + v.sx.b[i] * tp);
        r0 = 0.0 + (e0 / v.sx.K[i] + v.sx.a[i] * tp);
    } else {
        r0 = 0.0 + e0;
    }
    if (v.sy.active[j]) {
        size_t a = (size_t)(v.sy.aux[j] - 1) * g.nx + (i - 1);
        tp = (double)cur.psi_vzy[a];
        if (!isfinite(tp)) bad = 1;
        tp = tp + e1;
        prev.psi_vzy[a] = (float)(0.0 + v.sy.b[j] * tp);
        r1 = 0.0 + (e1 / v.sy.K[j] + v.sy.a[j] * tp);
    } else {
        r1 = 0.0 + e1;
    }
    if (!isfinite(r0) || !isfinite(r1)) bad = 1;
    prev.sxz[o] = (float)(0.0 + s0);
    prev.syz[o] = (float)(0.0 + s1);
    v.r0[w] = r0;
    v.r1[w] = r1;
    if (bad) flag(v, 0);
}

/* stress spatial transpose into cur.vz, rows/columns 1-h..n+h, then +0.0f */
template <int H>
__global__ void k_rev_gather_stress(Grid g, State cur, Rev v, double dh) {
    int I = blockIdx.x * blockDim.x + threadIdx.x + 1 - H;
    int J = blockIdx.y * blockDim.y + threadIdx.y + 1 - H;
    if (I > g.nx + H || J > g.ny + H) return;
    double scale[H + 1];
    int k, src;
#pragma unroll
    for (k = 1; k <= H; ++k) scale[k] = (double)c_hc[k] / dh;
    size_t o = fidx(g, J, I);
    float val = cur.vz[o];
    bool col_owned = (I >= 1 && I <= g.nx), row_owned = (J >= 1 && J <= g.ny);
    /* rows above: source (J-k, I), k = H..1 */
    if (col_owned)
        for (k = H; k >= 1; --k) {
            src = J - k;
            if (src >= 1 && src <= g.ny)
                val += (float)(0.0 + scale[k] * v.r1[oidx(g, src, I)]);
        }
    if (row_owned) {
        for (k = H; k >= 1; --k) {          /* left: source (J, I-k) */
            src = I - k;
            if (src >= 1 && src <= g.nx)
                val += (float)(0.0 + scale[k] * v.r0[oidx(g, J, src)]);
        }
        if (col_owned) {                    /* centre */
            size_t w = oidx(g, J, I);
            double centre = (0.0 - scale[1] * v.r0[w]) - scale[1] * v.r1[w];
            val += (float)centre;
        }
        for (k = 2; k <= H; ++k) {          /* right: source (J, I+k-1) */
            src = I + k - 1;
            if (src >= 1 && src <= g.nx)
                val += (float)(0.0 - scale[k] * v.r0[oidx(g, J, src)]);
        }
    }
    if (col_owned)
        for (k = 2; k <= H; ++k) {          /* rows below: source (J+k-1, I) */
            src = J + k - 1;
            if (src >= 1 && src <= g.ny)
                val += (float)(0.0 - scale[k] * v.r1[oidx(g, src, I)]);
        }
    val += 0.0f;
    cur.vz[o] = val;
}

__global__ void k_rev_surface_v(Grid g, State cur) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1, k;
    if (i > g.nx) return;
    for (k = 1; k <= g.h; ++k) {
        cur.vz[fidx(g, k, i)] += cur.vz[fidx(g, 1 - k, i)];
        cur.vz[fidx(g, 1 - k, i)] = 0.0f;
    }
}

/* source_transpose without the source cotangent (not used by the gradient):
 * bar_before = (float)(0.0 + (double)bar_after) on the full range */
__global__ void k_rev_source(Grid g, State cur, State prev, Rev v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1 - g.h;
    int j = blockIdx.y * blockDim.y + threadIdx.y - g.h;
    if (i > g.nx + g.h || j > g.ny + g.h + 1) return;
    size_t o = fidx(g, j, i);
    float a = cur.vz[o];
    if (!isfinite(a)) flag(v, 3);
    prev.vz[o] = (float)(0.0 + (double)a);
}

/* capture_material_velocity_cotangent + velocity_block_cells */
__global__ void k_rev_velocity(Grid g, State cur, State prev, Mat m, Rev v,
                               const float *qsum) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > g.nx || j > g.ny) return;
    size_t o = fidx(g, j, i), w = oidx(g, j, i);
    double dt = g.dt, dh = g.dh, ratio = dt / dh, gr, vv, q, tp, r0, r1, alpha;
    float rhoi = m.rhoi[w], qs = qsum[w];
    int bad = 0;

    if (!isfinite(qs)) flag(v, 4);
    gr = ratio * ((double)qs + 0.0) * (double)cur.vz[o];
    if (!isfinite(gr)) flag(v, 5);
    v.g_rhoi[w] += gr;

    vv = cur.vz[o];
    if (!(rhoi > 0.0f) || !isfinite(rhoi) || !isfinite(vv)) bad = 1;
    alpha = dt * (double)rhoi / dh;
    q = alpha * vv;
    if (!isfinite(q)) bad = 1;
    if (v.vx.active[i]) {
        size_t a = (size_t)(j - 1) * 2 * g.fw + (v.vx.aux[i] - 1);
        tp = (double)cur.psi_sxz_x[a];
        if (!isfinite(tp)) bad = 1;
        tp = tp + q;
        prev.psi_sxz_x[a] = (float)(0.0 + v.vx.b[i] * tp);
        r0 = 0.0 + (q / v.vx.K[i] + v.vx.a[i] * tp);
    } else {
        r0 = 0.0 + q;
    }
    if (v.vy.active[j]) {
        size_t a = (size_t)(v.vy.aux[j] - 1) * g.nx + (i - 1);
        tp = (double)cur.psi_syz_y[a];
        if (!isfinite(tp)) bad = 1;
        tp = tp + q;
        prev.psi_syz_y[a] = (float)(0.0 + v.vy.b[j] * tp);
        r1 = 0.0 + (q / v.vy.K[j] + v.vy.a[j] * tp);
    } else {
        r1 = 0.0 + q;
    }
    if (!isfinite(r0) || !isfinite(r1)) bad = 1;
    prev.vz[o] = (float)(0.0 + vv);
    v.r0[w] = r0;
    v.r1[w] = r1;
    if (bad) flag(v, 1);
}

/* velocity spatial transpose into prev.sxz (x line) and prev.syz (y line),
 * rows/columns 1-h..n+h, then +0.0f on both */
template <int H>
__global__ void k_rev_gather_velocity(Grid g, State prev, Rev v) {
    int I = blockIdx.x * blockDim.x + threadIdx.x + 1 - H;
    int J = blockIdx.y * blockDim.y + threadIdx.y + 1 - H;
    if (I > g.nx + H || J > g.ny + H) return;
    int k, src;
    size_t o = fidx(g, J, I);
    float sx = prev.sxz[o], sy = prev.syz[o];
    if (J >= 1 && J <= g.ny)
        for (src = I - H + 1; src <= I + H; ++src) {
            if (src < 1 || src > g.nx) continue;
            if (src <= I) {
                k = I - src + 1;
                sx += (float)(0.0 + (double)c_hc[k] * v.r0[oidx(g, J, src)]);
            } else {
                k = src - I;
                sx += (float)(0.0 - (double)c_hc[k] * v.r0[oidx(g, J, src)]);
            }
        }
    if (I >= 1 && I <= g.nx)
        for (src = J - H + 1; src <= J + H; ++src) {
            if (src < 1 || src > g.ny) continue;
            if (src <= J) {
                k = J - src + 1;
                sy += (float)(0.0 + (double)c_hc[k] * v.r1[oidx(g, src, I)]);
            } else {
                k = src - J;
                sy += (float)(0.0 - (double)c_hc[k] * v.r1[oidx(g, src, I)]);
            }
        }
    sx += 0.0f;
    sy += 0.0f;
    prev.sxz[o] = sx;
    prev.syz[o] = sy;
}

/* ------------------------------------------- SH-TOPO-FS-01 staircase */

/* Field offsets of the lists (fidx of the host), device pointers. */
struct Topo {
    int on;
    int nvm, nvz, nxz, nyz, nxm, nym;
    int *vm_dst, *vm_n, *vm_src;      /* vm_src: 3 per mirror */
    float *vm_w;
    int *vz, *xz, *yz;                /* zero lists */
    int *xm_dst, *xm_src, *ym_dst, *ym_src;
    /* transposes: targets with their contributions in CPU order */
    int nvt, nxt, nyt;
    int *vt_tgt, *vt_start, *vt_dst;  /* velocity: tgt += w * bar[dst] */
    float *vt_w;
    int *xt_tgt, *xt_start, *xt_dst;  /* stress: tgt -= bar[dst] */
    int *yt_tgt, *yt_start, *yt_dst;
};

__global__ void k_topo_zero(float *field, const int *idx, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) field[idx[t]] = 0.0f;
}

/* sh_topo_fs_velocity: v = w0 x0 (+ w1 x1 (+ w2 x2)) in float, n = 1 copies */
__global__ void k_topo_fwd_v(float *vz, const int *dst, const int *nsrc, const int *src,
                             const float *w, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, k;
    float v;
    if (t >= n) return;
    if (nsrc[t] == 1) {
        vz[dst[t]] = vz[src[3 * t]];
    } else {
        v = w[3 * t] * vz[src[3 * t]];
        for (k = 1; k < nsrc[t]; ++k) v += w[3 * t + k] * vz[src[3 * t + k]];
        vz[dst[t]] = v;
    }
}

__global__ void k_topo_fwd_s(float *field, const int *dst, const int *src, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) field[dst[t]] = -field[src[t]];
}

/* sh_topo_fs_velocity_adjoint: bar[tgt] += w * bar[dst] in mirror order
 * (n = 1 adds bar[dst]; w = 1 there, 1.0f * g == g) */
__global__ void k_topo_rev_v(float *vz, const int *tgt, const int *start, const int *dst,
                             const float *w, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, m;
    float v;
    if (t >= n) return;
    v = vz[tgt[t]];
    for (m = start[t]; m < start[t + 1]; ++m) v += w[m] * vz[dst[m]];
    vz[tgt[t]] = v;
}

/* sh_topo_fs_stress_adjoint: bar[tgt] -= bar[dst] in mirror order */
__global__ void k_topo_rev_s(float *field, const int *tgt, const int *start, const int *dst, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, m;
    float v;
    if (t >= n) return;
    v = field[tgt[t]];
    for (m = start[t]; m < start[t + 1]; ++m) v -= field[dst[m]];
    field[tgt[t]] = v;
}

#define TOPO_LAUNCH(n) (unsigned)(((n) + 127) / 128), 128

/* ------------------------------------------------------------ host side */

struct Ctx {
    int ready;
    Grid g;
    dsh_plan plan;
    float *fwd_state;               /* forward / replay state */
    float *bar_a, *bar_b;           /* reverse states */
    float *ckpt;                    /* checkpoints */
    size_t nckpt;
    float *inner;                   /* plan B inner checkpoints */
    size_t ninner;
    float *rec;                     /* records: slots x 3N */
    size_t nslots;
    float *mat;                     /* rhoi, fipjp, f (N each), dip, d (N*L each) */
    float *prof;                    /* 12 profiles of 2fw */
    int *geo;                       /* src_x, src_y, src_type, rec_x, rec_y */
    float *signals, *traces, *probe, *energy;
    double *coef, *sums, *r0, *r1, *bar;
    int *axes_i;                    /* 8 int arrays */
    double *axes_d;                 /* 12 double arrays */
    int *groups;                    /* cell_x, cell_y, start, group */
    int *flags;
    int have_history;
    dsh_timing timing;
    Topo topo;                      /* SH-TOPO-FS-01 lists (device) */
    void *topo_mem;                 /* one block for all lists */
};

static Ctx C;

static int axis_stride(int nx, int ny) { return (nx > ny ? nx : ny) + 1; }

static size_t bytes_for(const dsh_dims *d, const dsh_plan *p, size_t *parts) {
    Grid g;
    size_t N = (size_t)d->nx * d->ny, st, nck = 0, nin = 0, slots = 0, b = 0;
    memset(&g, 0, sizeof(g));
    g.nx = d->nx; g.ny = d->ny; g.h = d->h; g.L = d->mechanisms; g.fw = d->fw;
    g.P = d->nx + 2 * d->h + 2;
    g.F = (size_t)(d->ny + 2 * d->h + 2) * g.P;
    st = state_floats(g) * sizeof(float);
    if (p->kind == 0) slots = (size_t)d->nt;
    else if (p->kind == 1) { nck = (size_t)p->segments - 1; slots = (size_t)p->seg_len; }
    else if (p->kind == 2) { nck = (size_t)p->segments - 1; nin = (size_t)p->inner_segments - 1; slots = (size_t)p->inner_len; }
    b += 3 * st;                                   /* forward + two reverse states */
    b += nck * st + nin * st;                      /* checkpoints */
    b += slots * 3 * N * sizeof(float);            /* records */
    b += (3 * N + 2 * N * (size_t)d->mechanisms) * sizeof(float);   /* material */
    b += 12 * (size_t)(2 * d->fw > 0 ? 2 * d->fw : 1) * sizeof(float);
    b += (3 * (size_t)d->nsrc + 2 * (size_t)d->nrec + 8) * sizeof(int);
    b += ((size_t)d->nsrc * d->nt + (size_t)d->nrec * d->nt + d->nt + N) * sizeof(float);
    b += N * (size_t)(4 + 4 * d->mechanisms) * sizeof(double);      /* plan coefficients */
    b += 5 * N * sizeof(double) + 2 * N * sizeof(double);           /* sums, r0, r1 */
    b += (size_t)d->nt * d->nrec * sizeof(double);                   /* bar receiver */
    b += 8 * (size_t)axis_stride(d->nx, d->ny) * sizeof(int) + 12 * (size_t)axis_stride(d->nx, d->ny) * sizeof(double);
    b += (4 * (size_t)d->nrec + 8) * sizeof(int) + 64;
    if (parts) { parts[0] = st; parts[1] = nck; parts[2] = nin; parts[3] = slots; }
    return b;
}

extern "C" size_t dsh_bytes_needed(const struct dsh_dims *dims, const struct dsh_plan *plan) {
    return bytes_for(dims, plan, NULL);
}

extern "C" int dsh_device_query(struct dsh_device_info *info) {
    cudaDeviceProp prop;
    memset(info, 0, sizeof(*info));
    CK(cudaGetDeviceCount(&info->count));
    if (info->count < 1) return 0;
    CK(cudaSetDevice(0));
    CK(cudaGetDeviceProperties(&prop, 0));
    snprintf(info->name, sizeof(info->name), "%s", prop.name);
    info->cc_major = prop.major;
    info->cc_minor = prop.minor;
    CK(cudaFree(0));
    CK(cudaMemGetInfo(&info->free_bytes, &info->total_bytes));
    return 0;
}

extern "C" void dsh_destroy(void) {
    void *ptrs[] = {C.fwd_state, C.bar_a, C.bar_b, C.ckpt, C.inner, C.rec, C.mat, C.prof, C.geo,
                    C.signals, C.traces, C.probe, C.energy, C.coef, C.sums, C.r0, C.r1, C.bar,
                    C.axes_i, C.axes_d, C.groups, C.flags};
    size_t k;
    for (k = 0; k < sizeof(ptrs) / sizeof(ptrs[0]); ++k)
        if (ptrs[k]) cudaFree(ptrs[k]);
    if (C.topo_mem) cudaFree(C.topo_mem);
    memset(&C, 0, sizeof(C));
}

#define ALLOC(ptr, count) CK(cudaMalloc((void **)&(ptr), (count) * sizeof(*(ptr))))

extern "C" int dsh_create(const struct dsh_dims *d, const struct dsh_plan *p) {
    size_t parts[4], N, st;
    int fw2;
    if (C.ready) dsh_destroy();
    if (d->h < 1 || d->h > DSH_MAX_HALF_ORDER || d->mechanisms < 1 || d->mechanisms > 64 ||
            d->nx < 2 || d->ny < 2 || d->nt < 1 || d->nrec < 0 || d->nsrc < 0)
        return fail("invalid SH CUDA dimensions");
    bytes_for(d, p, parts);
    if (C.topo_mem) cudaFree(C.topo_mem);
    memset(&C, 0, sizeof(C));
    C.plan = *p;
    C.g.nx = d->nx; C.g.ny = d->ny; C.g.h = d->h; C.g.L = d->mechanisms; C.g.fw = d->fw;
    C.g.fs = d->free_surface; C.g.nt = d->nt; C.g.nrec = d->nrec; C.g.nsrc = d->nsrc;
    C.g.P = d->nx + 2 * d->h + 2;
    C.g.F = (size_t)(d->ny + 2 * d->h + 2) * C.g.P;
    C.g.N = N = (size_t)d->nx * d->ny;
    st = parts[0] / sizeof(float);
    C.nckpt = parts[1]; C.ninner = parts[2]; C.nslots = parts[3];
    fw2 = 2 * d->fw > 0 ? 2 * d->fw : 1;
    ALLOC(C.fwd_state, st);
    ALLOC(C.bar_a, st);
    ALLOC(C.bar_b, st);
    if (C.nckpt) ALLOC(C.ckpt, C.nckpt * st);
    if (C.ninner) ALLOC(C.inner, C.ninner * st);
    if (C.nslots) ALLOC(C.rec, C.nslots * 3 * N);
    ALLOC(C.mat, 3 * N + 2 * N * d->mechanisms);
    ALLOC(C.prof, 12 * (size_t)fw2);
    ALLOC(C.geo, 3 * (size_t)d->nsrc + 2 * (size_t)d->nrec + 8);
    ALLOC(C.signals, (size_t)d->nsrc * d->nt + 1);
    ALLOC(C.traces, (size_t)d->nrec * d->nt + 1);
    ALLOC(C.probe, (size_t)d->nt);
    ALLOC(C.energy, N);
    ALLOC(C.coef, N * (size_t)(4 + 4 * d->mechanisms));
    ALLOC(C.sums, 5 * N);
    ALLOC(C.r0, N);
    ALLOC(C.r1, N);
    ALLOC(C.bar, (size_t)d->nt * d->nrec + 1);
    ALLOC(C.axes_i, 8 * (size_t)axis_stride(d->nx, d->ny));
    ALLOC(C.axes_d, 12 * (size_t)axis_stride(d->nx, d->ny));
    ALLOC(C.groups, 4 * (size_t)d->nrec + 8);
    ALLOC(C.flags, 1);
    C.ready = 1;
    return 0;
}

extern "C" int dsh_upload_forward(const struct dsh_forward_inputs *in) {
    const Grid &g = C.g;
    size_t N = g.N, fw2 = 2 * g.fw > 0 ? 2 * g.fw : 1;
    const float *profs[12] = {in->K_x, in->a_x, in->b_x, in->K_x_half, in->a_x_half, in->b_x_half,
                              in->K_y, in->a_y, in->b_y, in->K_y_half, in->a_y_half, in->b_y_half};
    int k;
    if (!C.ready) return fail("SH CUDA context not created");
    C.g.dt = in->dt; C.g.dh = in->dh; C.g.dhi = in->dhi; C.g.dthalbe = in->dthalbe;
    CK(cudaMemcpyToSymbol(c_hc, in->hc, (size_t)(g.h + 1) * sizeof(float)));
    CK(cudaMemcpyToSymbol(c_bip, in->bip, (size_t)g.L * sizeof(float)));
    CK(cudaMemcpyToSymbol(c_bjm, in->bjm, (size_t)g.L * sizeof(float)));
    CK(cudaMemcpyToSymbol(c_cip, in->cip, (size_t)g.L * sizeof(float)));
    CK(cudaMemcpyToSymbol(c_cjm, in->cjm, (size_t)g.L * sizeof(float)));
    CK(cudaMemcpy(C.mat, in->rhoi, N * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(C.mat + N, in->fipjp, N * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(C.mat + 2 * N, in->f, N * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(C.mat + 3 * N, in->dip, N * g.L * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(C.mat + 3 * N + N * g.L, in->d, N * g.L * sizeof(float), cudaMemcpyHostToDevice));
    if (g.fw > 0)
        for (k = 0; k < 12; ++k)
            CK(cudaMemcpy(C.prof + k * fw2, profs[k], fw2 * sizeof(float), cudaMemcpyHostToDevice));
    if (g.nsrc > 0) {
        CK(cudaMemcpy(C.geo, in->src_x, g.nsrc * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(C.geo + g.nsrc, in->src_y, g.nsrc * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(C.geo + 2 * g.nsrc, in->src_type, g.nsrc * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(C.signals, in->signals, (size_t)g.nsrc * g.nt * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (g.nrec > 0) {
        CK(cudaMemcpy(C.geo + 3 * g.nsrc, in->rec_x, g.nrec * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(C.geo + 3 * g.nsrc + g.nrec, in->rec_y, g.nrec * sizeof(int), cudaMemcpyHostToDevice));
    }
    return 0;
}

static Mat mat_view(void) {
    Mat m;
    size_t N = C.g.N;
    m.rhoi = C.mat; m.fipjp = C.mat + N; m.f = C.mat + 2 * N;
    m.dip = C.mat + 3 * N; m.d = C.mat + 3 * N + N * C.g.L;
    return m;
}

static Prof prof_view(void) {
    Prof p;
    size_t fw2 = 2 * C.g.fw > 0 ? 2 * C.g.fw : 1;
    const float *b = C.prof;
    p.K_x = b; p.a_x = b + fw2; p.b_x = b + 2 * fw2;
    p.K_x_half = b + 3 * fw2; p.a_x_half = b + 4 * fw2; p.b_x_half = b + 5 * fw2;
    p.K_y = b + 6 * fw2; p.a_y = b + 7 * fw2; p.b_y = b + 8 * fw2;
    p.K_y_half = b + 9 * fw2; p.a_y_half = b + 10 * fw2; p.b_y_half = b + 11 * fw2;
    return p;
}

static dim3 owned_grid(void) {
    return dim3((C.g.nx + DSH_BX - 1) / DSH_BX, (C.g.ny + DSH_BY - 1) / DSH_BY);
}

/* one forward step n (1-based) on state s; records into slot pointers (may be NULL) */
static void forward_step(State s, int n, float *qsum, float *sx, float *sy,
                         int seismo, float *energy) {
    const Grid &g = C.g;
    Mat m = mat_view();
    Prof p = prof_view();
    dim3 blk(DSH_BX, DSH_BY), grd = owned_grid();
    int line = (g.nx + 127) / 128;
    switch (g.h) {
    case 2: k_fwd_velocity<2><<<grd, blk>>>(g, s, m, p, qsum); break;
    case 4: k_fwd_velocity<4><<<grd, blk>>>(g, s, m, p, qsum); break;
    default: break;
    }
    if (g.nsrc > 0)
        k_fwd_source<<<1, 1>>>(g, s, C.geo, C.geo + g.nsrc, C.geo + 2 * g.nsrc, C.signals, n);
    if (g.fs) k_fwd_surface_v<<<line, 128>>>(g, s);
    if (C.topo.on) {                       /* SH-TOPO-FS-01 V */
        const Topo &t = C.topo;
        if (t.nvm) k_topo_fwd_v<<<TOPO_LAUNCH(t.nvm)>>>(s.vz, t.vm_dst, t.vm_n, t.vm_src, t.vm_w, t.nvm);
        if (t.nvz) k_topo_zero<<<TOPO_LAUNCH(t.nvz)>>>(s.vz, t.vz, t.nvz);
    }
    switch (g.h) {
    case 2: k_fwd_stress<2><<<grd, blk>>>(g, s, m, p, sx, sy); break;
    case 4: k_fwd_stress<4><<<grd, blk>>>(g, s, m, p, sx, sy); break;
    default: break;
    }
    if (g.fs) k_fwd_surface_s<<<line, 128>>>(g, s);
    if (C.topo.on) {                       /* SH-TOPO-FS-01 S */
        const Topo &t = C.topo;
        if (t.nxz) k_topo_zero<<<TOPO_LAUNCH(t.nxz)>>>(s.sxz, t.xz, t.nxz);
        if (t.nyz) k_topo_zero<<<TOPO_LAUNCH(t.nyz)>>>(s.syz, t.yz, t.nyz);
        if (t.nxm) k_topo_fwd_s<<<TOPO_LAUNCH(t.nxm)>>>(s.sxz, t.xm_dst, t.xm_src, t.nxm);
        if (t.nym) k_topo_fwd_s<<<TOPO_LAUNCH(t.nym)>>>(s.syz, t.ym_dst, t.ym_src, t.nym);
    }
    if (energy) k_fwd_energy<<<grd, blk>>>(g, s, energy);
    if (seismo && g.nrec > 0)
        k_fwd_seismo<<<(g.nrec + 127) / 128, 128>>>(g, s, C.geo + 3 * g.nsrc,
                                                     C.geo + 3 * g.nsrc + g.nrec, C.traces, C.probe, n);
    else if (seismo)
        k_fwd_seismo<<<1, 1>>>(g, s, C.geo, C.geo, C.traces, C.probe, n);
}

static float *slot(size_t k, int which) {
    return C.rec + (k * 3 + which) * C.g.N;
}

static size_t state_n(void) { return state_floats(C.g); }

/* forward steps first..last (0-based step index n0 = n - 1), optionally
 * recording step k into slot k - rec_base */
static void forward_range(State s, int first, int last, long rec_base) {
    int k;
    for (k = first; k <= last; ++k) {
        if (rec_base >= 0) {
            size_t sl = (size_t)(k - rec_base);
            forward_step(s, k + 1, slot(sl, 0), slot(sl, 1), slot(sl, 2), 0, NULL);
        } else {
            forward_step(s, k + 1, NULL, NULL, NULL, 0, NULL);
        }
    }
}

extern "C" int dsh_forward(int keep_history, float *energy, float *traces, float *probe,
                           const struct dsh_host_state *fin) {
    const Grid &g = C.g;
    State s = state_at(g, C.fwd_state);
    size_t st = state_n();
    int n, seg_len = C.plan.seg_len;
    cudaEvent_t e0, e1;
    float ms = 0.0f;
    if (!C.ready) return fail("SH CUDA context not created");
    if (g.h != 2 && g.h != 4) return fail("SH CUDA: FD order %d not released", 2 * g.h);
    C.have_history = 0;
    CK(cudaMemset(C.fwd_state, 0, st * sizeof(float)));
    if (energy) CK(cudaMemcpy(C.energy, energy, g.N * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (n = 1; n <= g.nt; ++n) {
        if (keep_history && (C.plan.kind == 1 || C.plan.kind == 2) && (n - 1) > 0 &&
                ((n - 1) % seg_len) == 0) {
            size_t c = (size_t)((n - 1) / seg_len) - 1;     /* checkpoint before step n */
            CK(cudaMemcpyAsync(C.ckpt + c * st, C.fwd_state, st * sizeof(float),
                               cudaMemcpyDeviceToDevice));
        }
        if (keep_history && C.plan.kind == 0)
            forward_step(s, n, slot(n - 1, 0), slot(n - 1, 1), slot(n - 1, 2), 1,
                         energy ? C.energy : NULL);
        else
            forward_step(s, n, NULL, NULL, NULL, 1, energy ? C.energy : NULL);
    }
    CK(cudaGetLastError());
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    CK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    C.timing.forward_ms += ms;
    C.timing.forward_steps += g.nt;
    if (traces && g.nrec > 0)
        CK(cudaMemcpy(traces, C.traces, (size_t)g.nrec * g.nt * sizeof(float), cudaMemcpyDeviceToHost));
    if (probe) CK(cudaMemcpy(probe, C.probe, (size_t)g.nt * sizeof(float), cudaMemcpyDeviceToHost));
    if (energy) CK(cudaMemcpy(energy, C.energy, g.N * sizeof(float), cudaMemcpyDeviceToHost));
    if (fin) {
        size_t px = (size_t)g.ny * 2 * g.fw, py = (size_t)2 * g.fw * g.nx;
        CK(cudaMemcpy(fin->vz, s.vz, g.F * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(fin->sxz, s.sxz, g.F * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(fin->syz, s.syz, g.F * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(fin->r, s.r, g.F * g.L * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(fin->q, s.q, g.F * g.L * sizeof(float), cudaMemcpyDeviceToHost));
        if (g.fw > 0) {
            CK(cudaMemcpy(fin->psi_sxz_x, s.psi_sxz_x, px * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(fin->psi_vzx, s.psi_vzx, px * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(fin->psi_syz_y, s.psi_syz_y, py * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(fin->psi_vzy, s.psi_vzy, py * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }
    C.have_history = keep_history;
    return 0;
}

static void reverse_step(State cur, State prev, int n, const dsh_reverse_inputs *in, Rev v,
                         size_t sl) {
    const Grid &g = C.g;
    Mat m = mat_view();
    dim3 blk(DSH_BX, DSH_BY), grd = owned_grid();
    dim3 full((g.nx + 2 * g.h + DSH_BX - 1) / DSH_BX, (g.ny + 2 * g.h + 2 + DSH_BY - 1) / DSH_BY);
    dim3 ring((g.nx + 2 * g.h + DSH_BX - 1) / DSH_BX, (g.ny + 2 * g.h + DSH_BY - 1) / DSH_BY);
    int line = (g.nx + 127) / 128;
    size_t px = (size_t)g.ny * 2 * g.fw, py = (size_t)2 * g.fw * g.nx, pm = px > py ? px : py;
    int *gi = C.groups;

    if (pm > 0) k_rev_copy_psi<<<(unsigned)((pm + 255) / 256), 256>>>(g, cur, prev);
    if (in->ncells > 0)
        k_rev_receivers<<<(in->ncells + 127) / 128, 128>>>(
                g, cur, gi, gi + in->ncells, gi + 2 * in->ncells, gi + 3 * in->ncells + 1,
                C.bar + (size_t)n * g.nrec, in->ncells, v);
    if (g.fs) k_rev_surface_s<<<line, 128>>>(g, cur);
    if (C.topo.on) {                       /* SH-TOPO-FS-01 S^T: fold, then zero */
        const Topo &t = C.topo;
        if (t.nxt) k_topo_rev_s<<<TOPO_LAUNCH(t.nxt)>>>(cur.sxz, t.xt_tgt, t.xt_start, t.xt_dst, t.nxt);
        if (t.nyt) k_topo_rev_s<<<TOPO_LAUNCH(t.nyt)>>>(cur.syz, t.yt_tgt, t.yt_start, t.yt_dst, t.nyt);
        if (t.nxm) k_topo_zero<<<TOPO_LAUNCH(t.nxm)>>>(cur.sxz, t.xm_dst, t.nxm);
        if (t.nym) k_topo_zero<<<TOPO_LAUNCH(t.nym)>>>(cur.syz, t.ym_dst, t.nym);
        if (t.nxz) k_topo_zero<<<TOPO_LAUNCH(t.nxz)>>>(cur.sxz, t.xz, t.nxz);
        if (t.nyz) k_topo_zero<<<TOPO_LAUNCH(t.nyz)>>>(cur.syz, t.yz, t.nyz);
    }
    k_rev_copy_stress<<<full, blk>>>(g, cur, prev);
    k_rev_stress<<<grd, blk>>>(g, cur, prev, m, v, slot(sl, 1), slot(sl, 2));
    switch (g.h) {
    case 2: k_rev_gather_stress<2><<<ring, blk>>>(g, cur, v, (double)g.dh); break;
    case 4: k_rev_gather_stress<4><<<ring, blk>>>(g, cur, v, (double)g.dh); break;
    default: break;
    }
    if (g.fs) k_rev_surface_v<<<line, 128>>>(g, cur);
    if (C.topo.on) {                       /* SH-TOPO-FS-01 V^T: fold, then zero */
        const Topo &t = C.topo;
        if (t.nvt) k_topo_rev_v<<<TOPO_LAUNCH(t.nvt)>>>(cur.vz, t.vt_tgt, t.vt_start, t.vt_dst, t.vt_w, t.nvt);
        if (t.nvm) k_topo_zero<<<TOPO_LAUNCH(t.nvm)>>>(cur.vz, t.vm_dst, t.nvm);
        if (t.nvz) k_topo_zero<<<TOPO_LAUNCH(t.nvz)>>>(cur.vz, t.vz, t.nvz);
    }
    k_rev_source<<<full, blk>>>(g, cur, prev, v);
    k_rev_velocity<<<grd, blk>>>(g, cur, prev, m, v, slot(sl, 0));
    switch (g.h) {
    case 2: k_rev_gather_velocity<2><<<ring, blk>>>(g, prev, v); break;
    case 4: k_rev_gather_velocity<4><<<ring, blk>>>(g, prev, v); break;
    default: break;
    }
}

static int timed_begin(cudaEvent_t *e) {
    CK(cudaEventCreate(&e[0]));
    CK(cudaEventCreate(&e[1]));
    CK(cudaEventRecord(e[0]));
    return 0;
}

static int timed_end(cudaEvent_t *e, double *acc) {
    float ms = 0.0f;
    CK(cudaEventRecord(e[1]));
    CK(cudaEventSynchronize(e[1]));
    CK(cudaEventElapsedTime(&ms, e[0], e[1]));
    cudaEventDestroy(e[0]);
    cudaEventDestroy(e[1]);
    *acc += ms;
    return 0;
}

extern "C" int dsh_reverse(const struct dsh_reverse_inputs *in, double *const sums[5], int *flags) {
    const Grid &g = C.g;
    size_t N = g.N, st = state_n(), hn = (size_t)axis_stride(g.nx, g.ny);
    State fwd = state_at(g, C.fwd_state), a = state_at(g, C.bar_a), b = state_at(g, C.bar_b);
    State cur = a, prev = b, tmp;
    Rev v;
    int L = g.L, k, n, seg, inner, first, last, ifirst, ilast;
    cudaEvent_t ev[2];
    if (!C.ready || !C.have_history) return fail("SH CUDA reverse without a kept forward history");

    /* uploads */
    CK(cudaMemcpyToSymbol(c_ax, in->ax, (size_t)L * sizeof(double)));
    CK(cudaMemcpyToSymbol(c_ay, in->ay, (size_t)L * sizeof(double)));
    CK(cudaMemcpy(C.coef, in->coef, N * (size_t)(4 + 4 * L) * sizeof(double), cudaMemcpyHostToDevice));
    if (g.nrec > 0)
        CK(cudaMemcpy(C.bar, in->bar_receiver, (size_t)g.nt * g.nrec * sizeof(double), cudaMemcpyHostToDevice));
    {
        const int *ai[8] = {in->s_x_active, in->s_x_aux, in->s_y_active, in->s_y_aux,
                            in->v_x_active, in->v_x_aux, in->v_y_active, in->v_y_aux};
        const double *ad[12] = {in->s_x_K, in->s_x_a, in->s_x_b, in->s_y_K, in->s_y_a, in->s_y_b,
                                in->v_x_K, in->v_x_a, in->v_x_b, in->v_y_K, in->v_y_a, in->v_y_b};
        int lens[2] = {g.nx + 1, g.ny + 1};
        for (k = 0; k < 8; ++k)    /* x arrays have nx+1 entries, y arrays ny+1 */
            CK(cudaMemcpy(C.axes_i + (size_t)k * hn, ai[k], lens[(k / 2) % 2] * sizeof(int),
                          cudaMemcpyHostToDevice));
        for (k = 0; k < 12; ++k)
            CK(cudaMemcpy(C.axes_d + (size_t)k * hn, ad[k], lens[(k / 3) % 2] * sizeof(double),
                          cudaMemcpyHostToDevice));
    }
    if (in->ncells > 0) {
        int nc = in->ncells;
        CK(cudaMemcpy(C.groups, in->cell_x, nc * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(C.groups + nc, in->cell_y, nc * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(C.groups + 2 * nc, in->group_start, (nc + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(C.groups + 3 * nc + 1, in->group, in->group_start[nc] * sizeof(int),
                      cudaMemcpyHostToDevice));
    }
    memset(&v, 0, sizeof(v));
    v.coef = C.coef;
    {
        const int *I0 = C.axes_i;
        const double *D0 = C.axes_d;
        v.sx.active = I0;          v.sx.aux = I0 + hn;
        v.sy.active = I0 + 2 * hn; v.sy.aux = I0 + 3 * hn;
        v.vx.active = I0 + 4 * hn; v.vx.aux = I0 + 5 * hn;
        v.vy.active = I0 + 6 * hn; v.vy.aux = I0 + 7 * hn;
        v.sx.K = D0;          v.sx.a = D0 + hn;      v.sx.b = D0 + 2 * hn;
        v.sy.K = D0 + 3 * hn; v.sy.a = D0 + 4 * hn;  v.sy.b = D0 + 5 * hn;
        v.vx.K = D0 + 6 * hn; v.vx.a = D0 + 7 * hn;  v.vx.b = D0 + 8 * hn;
        v.vy.K = D0 + 9 * hn; v.vy.a = D0 + 10 * hn; v.vy.b = D0 + 11 * hn;
    }
    v.g_rhoi = C.sums; v.g_mu_x = C.sums + N; v.g_mu_y = C.sums + 2 * N;
    v.g_tau_x = C.sums + 3 * N; v.g_tau_y = C.sums + 4 * N;
    v.r0 = C.r0; v.r1 = C.r1; v.flags = C.flags;
    CK(cudaMemset(C.sums, 0, 5 * N * sizeof(double)));
    CK(cudaMemset(C.flags, 0, sizeof(int)));
    CK(cudaMemset(C.bar_a, 0, st * sizeof(float)));
    CK(cudaMemset(C.bar_b, 0, st * sizeof(float)));

#define REVERSE_RANGE(lo, hi, base) do { \
        if (timed_begin(ev)) return -1; \
        for (n = (hi); n >= (lo); --n) { \
            reverse_step(cur, prev, n, in, v, (size_t)(n - (base))); \
            tmp = cur; cur = prev; prev = tmp; \
        } \
        if (timed_end(ev, &C.timing.reverse_ms)) return -1; \
        C.timing.reverse_steps += (hi) - (lo) + 1; } while (0)
#define REPLAY(lo, hi, base) do { \
        if (timed_begin(ev)) return -1; \
        forward_range(fwd, (lo), (hi), (base)); \
        if (timed_end(ev, &C.timing.replay_ms)) return -1; \
        C.timing.replay_steps += (hi) - (lo) + 1; } while (0)

    if (C.plan.kind == 0) {
        REVERSE_RANGE(0, g.nt - 1, 0);
    } else if (C.plan.kind == 1) {
        for (seg = C.plan.segments - 1; seg >= 0; --seg) {
            first = seg * C.plan.seg_len;
            last = first + C.plan.seg_len - 1;
            if (last > g.nt - 1) last = g.nt - 1;
            if (first > last) continue;
            if (seg == 0) CK(cudaMemset(C.fwd_state, 0, st * sizeof(float)));
            else CK(cudaMemcpy(C.fwd_state, C.ckpt + (size_t)(seg - 1) * st, st * sizeof(float),
                               cudaMemcpyDeviceToDevice));
            REPLAY(first, last, first);
            REVERSE_RANGE(first, last, first);
        }
    } else {
        for (seg = C.plan.segments - 1; seg >= 0; --seg) {
            first = seg * C.plan.seg_len;
            last = first + C.plan.seg_len - 1;
            if (last > g.nt - 1) last = g.nt - 1;
            if (first > last) continue;
            /* outer replay: inner checkpoints k >= 1 at first + k * inner_len */
            if (seg == 0) CK(cudaMemset(C.fwd_state, 0, st * sizeof(float)));
            else CK(cudaMemcpy(C.fwd_state, C.ckpt + (size_t)(seg - 1) * st, st * sizeof(float),
                               cudaMemcpyDeviceToDevice));
            if (timed_begin(ev)) return -1;
            for (k = 1; k < C.plan.inner_segments; ++k) {
                ifirst = first + (k - 1) * C.plan.inner_len;
                ilast = ifirst + C.plan.inner_len - 1;
                if (ilast > last) ilast = last;
                if (ifirst <= ilast) {
                    forward_range(fwd, ifirst, ilast, -1);
                    C.timing.replay_steps += ilast - ifirst + 1;
                }
                CK(cudaMemcpyAsync(C.inner + (size_t)(k - 1) * st, C.fwd_state, st * sizeof(float),
                                   cudaMemcpyDeviceToDevice));
            }
            if (timed_end(ev, &C.timing.replay_ms)) return -1;
            for (inner = C.plan.inner_segments - 1; inner >= 0; --inner) {
                ifirst = first + inner * C.plan.inner_len;
                ilast = ifirst + C.plan.inner_len - 1;
                if (ilast > last) ilast = last;
                if (ifirst > ilast) continue;
                if (inner == 0) {
                    if (seg == 0) CK(cudaMemset(C.fwd_state, 0, st * sizeof(float)));
                    else CK(cudaMemcpy(C.fwd_state, C.ckpt + (size_t)(seg - 1) * st,
                                       st * sizeof(float), cudaMemcpyDeviceToDevice));
                } else {
                    CK(cudaMemcpy(C.fwd_state, C.inner + (size_t)(inner - 1) * st,
                                  st * sizeof(float), cudaMemcpyDeviceToDevice));
                }
                REPLAY(ifirst, ilast, ifirst);
                REVERSE_RANGE(ifirst, ilast, ifirst);
            }
        }
    }
#undef REVERSE_RANGE
#undef REPLAY
    CK(cudaGetLastError());
    CK(cudaMemcpy(flags, C.flags, sizeof(int), cudaMemcpyDeviceToHost));
    for (k = 0; k < 5; ++k)
        CK(cudaMemcpy(sums[k], C.sums + (size_t)k * N, N * sizeof(double), cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" void dsh_get_timing(struct dsh_timing *t) { *t = C.timing; }

/* SH-TOPO-FS-01: lists to field offsets; transposes as targets with their
 * contributions in the order the CPU loops visit them. */
static int topo_offset(int j, int i) {
    return (int)((size_t)(j + C.g.h) * C.g.P + (size_t)(i + C.g.h));
}

/* gather lists: for each contribution c (in CPU order) target tgt[c], source
 * dst[c], weight w[c]; targets ordered by first occurrence */
static void topo_gather(int nc, const int *tgt, const int *dst, const float *w, int *ntarget,
                        int *out_tgt, int *out_start, int *out_dst, float *out_w, int *slot) {
    int c, t, n = 0, *count = out_start;
    for (c = 0; c < nc; ++c)
        if (slot[tgt[c]] < 0) { slot[tgt[c]] = n; out_tgt[n] = tgt[c]; count[n + 1] = 0; ++n; }
    count[0] = 0;
    for (c = 0; c < nc; ++c) count[slot[tgt[c]] + 1]++;
    for (t = 0; t < n; ++t) count[t + 1] += count[t];
    {
        int *fill = (int *)malloc((size_t)(n + 1) * sizeof(int));
        for (t = 0; t < n; ++t) fill[t] = count[t];
        for (c = 0; c < nc; ++c) {
            int k = fill[slot[tgt[c]]]++;
            out_dst[k] = dst[c];
            if (out_w) out_w[k] = w[c];
        }
        free(fill);
    }
    for (t = 0; t < n; ++t) slot[out_tgt[t]] = -1;
    *ntarget = n;
}

extern "C" int dsh_upload_topo(const struct dsh_topo *t) {
    const Grid &g = C.g;
    Topo T;
    int *hi, *slot, nv3, k, m, nvc, nint, nflt, *p;
    float *hf, *pf;
    int *vc_tgt, *vc_dst, *xc_tgt, *xc_dst, *yc_tgt, *yc_dst;
    float *vc_w;
    void *dev;
    if (!C.ready) return fail("SH CUDA context not created");
    if (C.topo_mem) { cudaFree(C.topo_mem); C.topo_mem = NULL; }
    memset(&C.topo, 0, sizeof(C.topo));
    if (t == NULL) return 0;
    memset(&T, 0, sizeof(T));
    T.nvm = t->nvm; T.nvz = t->nvz; T.nxz = t->nxz; T.nyz = t->nyz; T.nxm = t->nxm; T.nym = t->nym;
    nv3 = 3 * t->nvm;
    nvc = 0;
    for (m = 0; m < t->nvm; ++m) nvc += t->vm_n[m];
    /* forward ints: vm_dst, vm_n, vm_src(3), vz, xz, yz, xm_dst, xm_src, ym_dst, ym_src;
     * reverse ints: vt_tgt, vt_start, vt_dst (nvc each, start +1), same for x, y */
    nint = t->nvm * 2 + nv3 + t->nvz + t->nxz + t->nyz + 2 * t->nxm + 2 * t->nym
         + (2 * nvc + 1) + (2 * t->nxm + 1) + (2 * t->nym + 1) + nvc + t->nxm + t->nym;
    nflt = nv3 + nvc;
    hi = (int *)calloc((size_t)nint + 1, sizeof(int));
    hf = (float *)calloc((size_t)nflt + 1, sizeof(float));
    slot = (int *)malloc(g.F * sizeof(int));
    vc_tgt = (int *)malloc(((size_t)nvc + 1) * sizeof(int));
    vc_dst = (int *)malloc(((size_t)nvc + 1) * sizeof(int));
    vc_w = (float *)malloc(((size_t)nvc + 1) * sizeof(float));
    xc_tgt = (int *)malloc(((size_t)t->nxm + 1) * sizeof(int));
    xc_dst = (int *)malloc(((size_t)t->nxm + 1) * sizeof(int));
    yc_tgt = (int *)malloc(((size_t)t->nym + 1) * sizeof(int));
    yc_dst = (int *)malloc(((size_t)t->nym + 1) * sizeof(int));
    if (!hi || !hf || !slot || !vc_tgt || !vc_dst || !vc_w || !xc_tgt || !xc_dst || !yc_tgt || !yc_dst)
        return fail("SH CUDA staircase: host allocation failed");
    for (size_t q = 0; q < g.F; ++q) slot[q] = -1;
    p = hi; pf = hf;
    /* forward lists */
    int *h_vm_dst = p; p += t->nvm;
    int *h_vm_n = p; p += t->nvm;
    int *h_vm_src = p; p += nv3;
    float *h_vm_w = pf; pf += nv3;
    int *h_vz = p; p += t->nvz;
    int *h_xz = p; p += t->nxz;
    int *h_yz = p; p += t->nyz;
    int *h_xm_dst = p; p += t->nxm;
    int *h_xm_src = p; p += t->nxm;
    int *h_ym_dst = p; p += t->nym;
    int *h_ym_src = p; p += t->nym;
    for (m = 0; m < t->nvm; ++m) {
        h_vm_dst[m] = topo_offset(t->vm_j[m], t->vm_i[m]);
        h_vm_n[m] = t->vm_n[m];
        if (t->vm_n[m] < 1 || t->vm_n[m] > 3) return fail("SH CUDA staircase: mirror with %d sources", t->vm_n[m]);
        for (k = 0; k < 3; ++k) {
            h_vm_src[3 * m + k] = k < t->vm_n[m] ? topo_offset(t->vm_sj[3 * m + k], t->vm_si[3 * m + k]) : 0;
            h_vm_w[3 * m + k] = k < t->vm_n[m] ? t->vm_w[3 * m + k] : 0.0f;
        }
    }
    for (m = 0; m < t->nvz; ++m) h_vz[m] = topo_offset(t->vz_j[m], t->vz_i[m]);
    for (m = 0; m < t->nxz; ++m) h_xz[m] = topo_offset(t->xz_j[m], t->xz_i[m]);
    for (m = 0; m < t->nyz; ++m) h_yz[m] = topo_offset(t->yz_j[m], t->yz_i[m]);
    for (m = 0; m < t->nxm; ++m) {
        h_xm_dst[m] = topo_offset(t->xm_j[m], t->xm_i[m]);
        h_xm_src[m] = topo_offset(t->xm_sj[m], t->xm_si[m]);
    }
    for (m = 0; m < t->nym; ++m) {
        h_ym_dst[m] = topo_offset(t->ym_j[m], t->ym_i[m]);
        h_ym_src[m] = topo_offset(t->ym_sj[m], t->ym_si[m]);
    }
    /* contributions in CPU order */
    k = 0;
    for (m = 0; m < t->nvm; ++m) {
        int n;
        for (n = 0; n < t->vm_n[m]; ++n) {
            vc_tgt[k] = h_vm_src[3 * m + n];
            vc_dst[k] = h_vm_dst[m];
            vc_w[k] = t->vm_n[m] == 1 ? 1.0f : t->vm_w[3 * m + n];
            ++k;
        }
    }
    for (m = 0; m < t->nxm; ++m) { xc_tgt[m] = h_xm_src[m]; xc_dst[m] = h_xm_dst[m]; }
    for (m = 0; m < t->nym; ++m) { yc_tgt[m] = h_ym_src[m]; yc_dst[m] = h_ym_dst[m]; }
    int *h_vt_tgt = p; p += nvc;
    int *h_vt_start = p; p += nvc + 1;
    int *h_vt_dst = p; p += nvc;
    float *h_vt_w = pf; pf += nvc;
    int *h_xt_tgt = p; p += t->nxm;
    int *h_xt_start = p; p += t->nxm + 1;
    int *h_xt_dst = p; p += t->nxm;
    int *h_yt_tgt = p; p += t->nym;
    int *h_yt_start = p; p += t->nym + 1;
    int *h_yt_dst = p; p += t->nym;
    topo_gather(nvc, vc_tgt, vc_dst, vc_w, &T.nvt, h_vt_tgt, h_vt_start, h_vt_dst, h_vt_w, slot);
    topo_gather(t->nxm, xc_tgt, xc_dst, NULL, &T.nxt, h_xt_tgt, h_xt_start, h_xt_dst, NULL, slot);
    topo_gather(t->nym, yc_tgt, yc_dst, NULL, &T.nyt, h_yt_tgt, h_yt_start, h_yt_dst, NULL, slot);
    if ((size_t)(p - hi) > (size_t)nint || (size_t)(pf - hf) > (size_t)nflt)
        return fail("SH CUDA staircase: list layout overflow");
    /* one device block: ints, then floats */
    CK(cudaMalloc(&dev, ((size_t)nint + 1) * sizeof(int) + ((size_t)nflt + 1) * sizeof(float)));
    C.topo_mem = dev;
    CK(cudaMemcpy(dev, hi, ((size_t)nint + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy((int *)dev + nint + 1, hf, ((size_t)nflt + 1) * sizeof(float), cudaMemcpyHostToDevice));
    {
        int *di = (int *)dev;
        float *df = (float *)((int *)dev + nint + 1);
#define DEVI(hp) (di + ((hp) - hi))
#define DEVF(hp) (df + ((hp) - hf))
        T.vm_dst = DEVI(h_vm_dst); T.vm_n = DEVI(h_vm_n); T.vm_src = DEVI(h_vm_src); T.vm_w = DEVF(h_vm_w);
        T.vz = DEVI(h_vz); T.xz = DEVI(h_xz); T.yz = DEVI(h_yz);
        T.xm_dst = DEVI(h_xm_dst); T.xm_src = DEVI(h_xm_src);
        T.ym_dst = DEVI(h_ym_dst); T.ym_src = DEVI(h_ym_src);
        T.vt_tgt = DEVI(h_vt_tgt); T.vt_start = DEVI(h_vt_start); T.vt_dst = DEVI(h_vt_dst);
        T.vt_w = DEVF(h_vt_w);
        T.xt_tgt = DEVI(h_xt_tgt); T.xt_start = DEVI(h_xt_start); T.xt_dst = DEVI(h_xt_dst);
        T.yt_tgt = DEVI(h_yt_tgt); T.yt_start = DEVI(h_yt_start); T.yt_dst = DEVI(h_yt_dst);
#undef DEVI
#undef DEVF
    }
    T.on = 1;
    C.topo = T;
    free(hi); free(hf); free(slot); free(vc_tgt); free(vc_dst); free(vc_w);
    free(xc_tgt); free(xc_dst); free(yc_tgt); free(yc_dst);
    return 0;
}
