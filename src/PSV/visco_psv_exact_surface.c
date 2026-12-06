/* PSV-P-3: flat free surface of the exact viscoelastic P/SV path.
 *
 * The surface lies on the sxx/syy/vx row j=1 of the top ranks.  Ghost rows
 * j=0,-1 are algebraic and regenerated before every use:
 *
 *   stress (after the source):  syy[1]=0, syy[1-m]=-syy[1+m], sxy[1-m]=-sxy[m]
 *   velocity (before stress):   vx[0]  = vx[2] + 2 DH W,  W = sum w_r Qyx[1+r]
 *                               vy[0]  = vy[1] - DH ey,   vy[-1] = vy[2] - 3 DH ey
 *
 * with w = (35,-35,21,-5)/16 and the a3 elimination of the vertical strain
 * rate from syy_new[1] = 0 including the GSLS memory (L=1):
 *
 *   F' = f - h b d,  G' = g - h b e,  h = DT/2,  b = bjm, c = cjm
 *   ey = -ex + (2 F' ex - h (1 + b c) q_old) / G'.
 *
 * Qxx (=ex) and Qyx are the x-CPML corrected operands that the subsequent
 * stress update computes; they are evaluated here with identical float
 * arithmetic but without advancing the CPML memories, so each memory is
 * advanced exactly once per step.  The ordinary FD4 vertical derivative of
 * vy at j=1 then reproduces ey (9/8 - 3/24 = 1), and the surface row is
 * advanced by the unchanged volume formulas.  Contract:
 * docs/psv_p3_free_surface.md.  The historical surface routines
 * surface_elastic_PML_PSV/surface_visc_PML_PSV are not used here. */
#include "fd.h"

int visco_psv_exact_supported(void);

static const float surface_w[4] = {35.0f / 16.0f, -35.0f / 16.0f,
                                   21.0f / 16.0f, -5.0f / 16.0f};

/* Forward modelling (MODE=0) keeps the historical surface unless record
 * 170 FREE_SURF_EXACT=1 selects the exact-path surface (owner decision
 * 2026-12-02, option C), so that synthetic data can be computed with the
 * operator of the exact FWI.  check_mode_phys() validates the envelope. */
static int exact_surface_forward_requested(void) {
    extern int MODE, FREE_SURF_EXACT;
    return MODE == 0 && FREE_SURF_EXACT == 1;
}

/* One stdout line per process and run naming the surface in use. */
void visco_psv_surface_log(int exact) {
    extern int FREE_SURF, MYID;
    static int logged = 0;
    if (!FREE_SURF || logged || MYID != 0) return;
    logged = 1;
    printf(" Free surface (FREE_SURF=1): %s\n", exact
           ? "exact visco-PSV surface (PSV-P-3, M9d3 closure + a3)"
           : "historical routine surface_visc_PML_PSV / surface_elastic_PML_PSV");
}

int visco_psv_exact_free_surface(void) {
    extern int FREE_SURF;
    return FREE_SURF && (visco_psv_exact_supported() ||
                         exact_surface_forward_requested());
}

float visco_psv_exact_surface_weight(int r) { return surface_w[r]; }

/* PSV-P-4: S = sum_k (2k-1) hc_k of the FD8 coefficients, in float and in
 * this order (the CUDA kernels repeat it). */
float visco_psv_exact_surface_sum(const float *hc) {
    float s = hc[1];
    s += 3.0f * hc[2];
    s += 5.0f * hc[3];
    s += 7.0f * hc[4];
    return s;
}

/* Corrected x operands of one cell exactly as update_s_visc_PML_PSV (FD4)
 * computes them, without storing the advanced CPML memories. */
static void corrected_x_operands(int j, int i, float **vx, float **vy,
                                 float **psi_vxx, float **psi_vyx,
                                 float *K_x, float *a_x, float *b_x,
                                 float *K_x_half, float *a_x_half,
                                 float *b_x_half, float *hc,
                                 float *qxx, float *qyx) {
    extern float DH;
    extern int NX, FW, BOUNDARY, POS[3], NPROCX, FDORDER;
    float dhi = 1.0 / DH;
    float vxx, vyx;
    if (FDORDER == 8) {   /* PSV-P-4: as the case-8 loop of update_s */
        vxx = (  hc[1] * (vx[j][i]     - vx[j][i - 1])
               + hc[2] * (vx[j][i + 1] - vx[j][i - 2])
               + hc[3] * (vx[j][i + 2] - vx[j][i - 3])
               + hc[4] * (vx[j][i + 3] - vx[j][i - 4])) * dhi;
        vyx = (  hc[1] * (vy[j][i + 1] - vy[j][i])
               + hc[2] * (vy[j][i + 2] - vy[j][i - 1])
               + hc[3] * (vy[j][i + 3] - vy[j][i - 2])
               + hc[4] * (vy[j][i + 4] - vy[j][i - 3])) * dhi;
    } else {
        vxx = (hc[1] * (vx[j][i] - vx[j][i - 1])
             + hc[2] * (vx[j][i + 1] - vx[j][i - 2])) * dhi;
        vyx = (hc[1] * (vy[j][i + 1] - vy[j][i])
             + hc[2] * (vy[j][i + 2] - vy[j][i - 1])) * dhi;
    }
    /* The x-CPML memories are 2*FW wide: read them only inside a branch. */
    float psi_xx, psi_yx;
    int h1;
    if ((!BOUNDARY) && (POS[1] == 0) && (i <= FW)) {
        psi_xx = b_x[i] * psi_vxx[j][i] + a_x[i] * vxx;
        vxx = vxx / K_x[i] + psi_xx;
        psi_yx = b_x_half[i] * psi_vyx[j][i] + a_x_half[i] * vyx;
        vyx = vyx / K_x_half[i] + psi_yx;
    }
    if ((!BOUNDARY) && (POS[1] == NPROCX - 1) && (i >= NX - FW + 1)) {
        h1 = i - NX + 2 * FW;
        psi_xx = b_x[h1] * psi_vxx[j][h1] + a_x[h1] * vxx;
        vxx = vxx / K_x[h1] + psi_xx;
        psi_yx = b_x_half[h1] * psi_vyx[j][h1] + a_x_half[h1] * vyx;
        vyx = vyx / K_x_half[h1] + psi_yx;
    }
    *qxx = vxx;
    *qyx = vyx;
}

float visco_psv_exact_surface_ey(float ex, float q_old, float f, float g,
                                 float d, float e, float b, float c) {
    extern float DT;
    float h = DT / 2.0;
    float hb = h * b;
    float fp = f - hb * d;
    float gp = g - hb * e;
    float memory = h * (1.0f + b * c);
    float numerator = (2.0f * fp) * ex - memory * q_old;
    return numerator / gp - ex;
}

void visco_psv_exact_surface_ghosts(float **vx, float **vy, float ***q,
        float **f, float **g, float ***d, float ***e, float *bjm, float *cjm,
        float **psi_vxx, float **psi_vyx, float *K_x, float *a_x, float *b_x,
        float *K_x_half, float *a_x_half, float *b_x_half, float *hc) {
    extern float DH;
    extern int NX, POS[3], FDORDER;
    int i, r;
    if (POS[2] != 0) return;
    for (i = 1; i <= NX; ++i) {
        float qxx, qyx[4], unused, w = 0.0f, ey;
        corrected_x_operands(1, i, vx, vy, psi_vxx, psi_vyx, K_x, a_x, b_x,
                             K_x_half, a_x_half, b_x_half, hc, &qxx, &qyx[0]);
        for (r = 1; r < 4; ++r)
            corrected_x_operands(1 + r, i, vx, vy, psi_vxx, psi_vyx, K_x, a_x,
                                 b_x, K_x_half, a_x_half, b_x_half, hc,
                                 &unused, &qyx[r]);
        for (r = 0; r < 4; ++r) w += surface_w[r] * qyx[r];
        ey = visco_psv_exact_surface_ey(qxx, q[1][i][1], f[1][i], g[1][i],
                                        d[1][i][1], e[1][i][1], bjm[1], cjm[1]);
        if (FDORDER == 8) {
            /* PSV-P-4 (c): linear continuation over three vx and four vy
             * ghost rows; the vy ghosts carry ey/S, so that the FD8 vertical
             * derivative at j=1 is ey (sum_k hc_k (2k-1) ey/S = ey). */
            float ey_s = ey / visco_psv_exact_surface_sum(hc);
            int m;
            for (m = 1; m <= 3; ++m)
                vx[1 - m][i] = vx[1 + m][i] + ((float)(2 * m) * DH) * w;
            for (m = 1; m <= 4; ++m)
                vy[1 - m][i] = vy[m][i] - ((float)(2 * m - 1) * DH) * ey_s;
            continue;
        }
        vx[0][i] = vx[2][i] + (2.0f * DH) * w;
        vy[0][i] = vy[1][i] - DH * ey;
        vy[-1][i] = vy[2][i] - (3.0f * DH) * ey;
    }
}

void visco_psv_exact_surface_stress(float **syy, float **sxy) {
    extern int NX, POS[3], FDORDER;
    int i, m;
    if (POS[2] != 0) return;
    for (i = 1; i <= NX; ++i) {
        syy[1][i] = 0.0f;
        syy[0][i] = -syy[2][i];
        syy[-1][i] = -syy[3][i];
        sxy[0][i] = -sxy[1][i];
        sxy[-1][i] = -sxy[2][i];
        /* PSV-P-4: FD8 reads two more mirror rows */
        for (m = 3; m <= FDORDER / 2; ++m) {
            syy[1 - m][i] = -syy[1 + m][i];
            sxy[1 - m][i] = -sxy[m][i];
        }
    }
}

/* Grid rule (owner decision P-3, item 4): warn, never reject, when fewer
 * than 15 grid points fall on the shortest Rayleigh wavelength at the
 * highest frequency in use: FC of the current stage with TIME_FILT, else
 * 2/TS (as checkfd_ssg_visc).  The Rayleigh speed is bounded below by
 * 0.87 Vs for any non-negative Poisson ratio; 0.87 * Vs_min is used.
 * The message is written once per distinct highest frequency. */
void visco_psv_exact_surface_grid_check(float **vs) {
    extern float DH, TS, FC;
    extern int NX, NY, TIME_FILT, MYID_SHOT;
    extern MPI_Comm SHOT_COMM;
    extern FILE *FP;
    static float last_fmax = -1.0f;
    float local = 1.0e30f, global, fmax = TIME_FILT ? FC : 2.0f / TS;
    double points;
    int i, j;
    for (j = 1; j <= NY; ++j)
        for (i = 1; i <= NX; ++i)
            if (vs[j][i] < local) local = vs[j][i];
    MPI_Allreduce(&local, &global, 1, MPI_FLOAT, MPI_MIN, SHOT_COMM);
    if (fmax == last_fmax || !(fmax > 0.0f)) return;
    last_fmax = fmax;
    points = 0.87 * global / ((double)fmax * DH);
    if (points < 15.0 && MYID_SHOT == 0) {
        char message[320];
        snprintf(message, sizeof(message),
                 " WARNING (exact visco PSV free surface): %.1f grid points per Rayleigh"
                 " wavelength at %.2f Hz (0.87*Vs_min=%.1f m/s, DH=%.3f m); at least 15,"
                 " preferably 20, are recommended.\n",
                 points, fmax, 0.87 * global, DH);
        if (FP) fprintf(FP, "%s", message);
        fprintf(stdout, "%s", message);
    }
}

/* Envelope checks that need the local geometry and acquisition: at least
 * four owned rows on the top ranks (cubic extrapolation, FD4 mirrors), no
 * bottom CPML inside those rows, and no source in the surface row j=1. */
void visco_psv_exact_surface_check_sources(float **srcpos_loc, int nsrc_loc) {
    extern int POS[3], NY, FW, NPROCY, FDORDER;
    int l;
    if (!visco_psv_exact_free_surface() || POS[2] != 0) return;
    if (NY < 4)
        err(" Exact visco PSV free surface needs at least four owned rows on the top ranks. ");
    if (FDORDER == 8 && NY < 5)   /* PSV-P-4: mirror syy[-3] = -syy[5] */
        err(" Exact visco PSV free surface with FD_ORDER=8 needs at least five owned rows on the top ranks. ");
    if (NPROCY == 1 && FW >= NY - 3)
        err(" Exact visco PSV free surface: the bottom CPML overlaps the four surface rows (FW < NY-3). ");
    for (l = 1; l <= nsrc_loc; ++l)
        if ((int)srcpos_loc[2][l] == 1)
            err(" Exact visco PSV free surface rejects a source in the surface row j=1. ");
}
