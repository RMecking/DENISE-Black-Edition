/* SH-CUDA-01: exact viscoelastic SH forward, reverse and material-gradient
 * sums on one CUDA device (docs/sh_cuda_01_contract.md).
 *
 * Flat C ABI between the host module src/SH/sh_cuda_exact.c (which knows the
 * DENISE structures) and the device module src/CUDA/sh_visc_exact.cu.  Layouts:
 *   field  F = (ny + 2h + 2) x (nx + 2h + 2) floats, logical [j][i] with
 *          j, i from -h, element (j + h) * (nx + 2h + 2) + (i + h); this is
 *          the contiguous block of the host matrix(-nd+1, NY+nd, -nd+1, NX+nd)
 *          with nd = h + 1;
 *   memory variables r, q: F x L floats, [j][i][l] with l fastest (host
 *          f3tensor block);
 *   psi_x (psi_sxz_x, psi_vzx): ny x 2fw, psi_y (psi_syz_y, psi_vzy): 2fw x nx;
 *   owned: ny x nx, element (j - 1) * nx + (i - 1).
 * All functions return 0 on success and -1 on a diagnosed failure
 * (dsh_last_error). */
#ifndef DENISE_CUDA_SH_H
#define DENISE_CUDA_SH_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DSH_MAX_HALF_ORDER 6

struct dsh_dims {
    int nx, ny, h, mechanisms, fw, free_surface, nt, nrec, nsrc;
};

/* kind 0: full storage (every record), 1: plan A (one level, segments of
 * seg_len steps), 2: plan B (outer segments of seg_len steps, inner segments
 * of inner_len steps). */
struct dsh_plan {
    int kind;
    int segments, seg_len;
    int inner_segments, inner_len;
};

struct dsh_device_info {
    int count;
    char name[256];
    int cc_major, cc_minor;
    size_t total_bytes, free_bytes;
};

/* Forward inputs, binary32 exactly as the CPU kernels read them. */
struct dsh_forward_inputs {
    float dt, dh, dhi, dthalbe;          /* DT, DH, (float)(1.0/DH), (float)(DT/2.0) */
    const float *hc;                     /* hc[1..h], length h + 1 */
    const float *rhoi, *fipjp, *f;       /* owned */
    const float *dip, *d;                /* owned x L, l fastest */
    const float *bip, *bjm, *cip, *cjm;  /* [L], element l - 1 */
    /* CPML profiles, length 2fw, element a - 1 */
    const float *K_x, *a_x, *b_x, *K_x_half, *a_x_half, *b_x_half;
    const float *K_y, *a_y, *b_y, *K_y_half, *a_y_half, *b_y_half;
    const int *src_x, *src_y, *src_type; /* nsrc */
    const float *signals;                /* nsrc x nt, sample n (1..nt) at n - 1 */
    const int *rec_x, *rec_y;            /* nrec */
};

/* Reverse inputs: double values exactly as the CPU reverse step forms them. */
struct dsh_reverse_inputs {
    const double *coef;                  /* owned x (4 + 4L), K-7 plan layout */
    const double *ax, *ay;               /* [L]: (double)bip * cip, (double)bjm * cjm */
    /* CPML selections of the reverse step: active/aux (int) and K, a, b
     * (double) per column 1..nx and row 1..ny (element 0 unused). */
    const int *s_x_active, *s_x_aux, *s_y_active, *s_y_aux;
    const double *s_x_K, *s_x_a, *s_x_b, *s_y_K, *s_y_a, *s_y_b;
    const int *v_x_active, *v_x_aux, *v_y_active, *v_y_aux;
    const double *v_x_K, *v_x_a, *v_x_b, *v_y_K, *v_y_a, *v_y_b;
    /* receiver cotangent groups: ncells distinct receiver cells in order of
     * first occurrence; cell c at (cell_x[c], cell_y[c]) takes the receivers
     * group[group_start[c] .. group_start[c + 1] - 1] in receiver order */
    int ncells;
    const int *cell_x, *cell_y, *group_start, *group;
    const double *bar_receiver;          /* nt x nrec, step n at n * nrec */
};

struct dsh_host_state {                  /* host blocks of the final forward state */
    float *vz, *sxz, *syz;               /* field */
    float *r, *q;                        /* field x L */
    float *psi_sxz_x, *psi_vzx;          /* ny x 2fw */
    float *psi_syz_y, *psi_vzy;          /* 2fw x nx */
};

struct dsh_timing {
    double forward_ms, replay_ms, reverse_ms, upload_ms, download_ms;
    long long forward_steps, replay_steps, reverse_steps;
};

/* SH-TOPO-FS-01 stage 3b: staircase free surface (docs/sh_topo_fs_01_contract.md).
 * The lists of src/SH/sh_topo_fs.c in its order, positions (j, i) of the
 * owned grid.  Velocity mirror m writes node (vm_j, vm_i) from vm_n[m] soil
 * nodes (vm_sj, vm_si)[3m + k] with weights vm_w[3m + k] (vm_n = 1: copy);
 * vz_*: the other air nodes (set to 0).  Stress: xz_*, yz_* set to 0, then
 * xm_*, ym_* odd mirrors from (xm_sj, xm_si), (ym_sj, ym_si).  The device
 * applies the forward maps after the FREE_SURF positions of the step and the
 * transposes as per-target gathers in the CPU fold order. */
struct dsh_topo {
    int nvm;
    const int *vm_j, *vm_i, *vm_n, *vm_sj, *vm_si;
    const float *vm_w;
    int nvz;
    const int *vz_j, *vz_i;
    int nxz;
    const int *xz_j, *xz_i;
    int nyz;
    const int *yz_j, *yz_i;
    int nxm;
    const int *xm_j, *xm_i, *xm_sj, *xm_si;
    int nym;
    const int *ym_j, *ym_i, *ym_sj, *ym_si;
};

const char *dsh_last_error(void);
int dsh_device_query(struct dsh_device_info *info);
/* device bytes of all buffers dsh_create allocates for dims and plan */
size_t dsh_bytes_needed(const struct dsh_dims *dims, const struct dsh_plan *plan);
int dsh_create(const struct dsh_dims *dims, const struct dsh_plan *plan);
void dsh_destroy(void);
int dsh_upload_forward(const struct dsh_forward_inputs *in);
/* One forward run of nt steps from the zero state.  keep_history: store the
 * plan's checkpoints (or all records) for dsh_reverse.  energy (owned, may be
 * NULL): energy += vz^2 after every step.  traces: nrec x nt (sample n at
 * n - 1).  probe: nt values vz[ny/2][nx/2] after the velocity update of each
 * step's start (the CPU stability check).  final_state may be NULL. */
int dsh_forward(int keep_history, float *energy, float *traces, float *probe,
                const struct dsh_host_state *final_state);
/* Reverse sweep of the last kept forward history; sums: 5 owned double fields
 * g_rhoi, g_mu_x, g_mu_y, g_tau_x, g_tau_y. *flags != 0 marks a value check
 * the CPU step would have failed (bit 0 stress, 1 velocity, 2 receiver,
 * 3 source range, 4 observable, 5 capture). */
int dsh_reverse(const struct dsh_reverse_inputs *in, double *const sums[5], int *flags);
void dsh_get_timing(struct dsh_timing *timing);
/* Upload the staircase lists (after dsh_create; replaces earlier lists).
 * NULL switches the staircase off.  dsh_create drops the lists. */
int dsh_upload_topo(const struct dsh_topo *topo);

#ifdef __cplusplus
}
#endif

#endif
