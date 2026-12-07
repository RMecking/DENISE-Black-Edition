/* PSV-P-3 evidence 5: the exact visco-PSV production kernels with the new
 * free surface, run without attenuation (d = e = dip = 0, homogeneous
 * lambda/mu/rho, no CPML), for comparison with the independently verified
 * M9 elastic forward operator.
 *
 * Production calls, in the exact-path order: update_v_PML_PSV, sampling,
 * visco_psv_exact_surface_ghosts, update_s_visc_PML_PSV, explosive source
 * into sxx/syy, visco_psv_exact_surface_stress.
 *
 * Input  (argv[1]): int nx, ny, nt, si, sj, nrec; float dh, dt, lam, mu,
 *                   rho; float source[nt]; int rec_i[nrec], rec_j[nrec]
 *                   (one-based DENISE indices).
 * Output (argv[2]): float data[nt][nrec][2] (vx, vy). */
#include "fd.h"

float DT, DH, TS = 1.0f, FC = 0.0f, *FL;
int TIME_FILT = 0, FREE_SURF_EXACT = 0;
MPI_Comm SHOT_COMM;
int MYID = 0, FDORDER = 4, INVMAT1 = 1, FW = 0, FREE_SURF = 1, BOUNDARY = 0;
int GRAD_FORM = 2, NPROCX = 1, NPROCY = 1, POS[3] = {0, 0, 0}, L = 1;
int NX, NY, MODE = 1, QUELLTYP = 1, QUELLTYPB = 1, MYID_SHOT = 0;
FILE *FP;

int visco_psv_exact_supported(void) { return 1; }
void visco_psv_exact_strain(int j, int i, float a, float b, float c, float d) {
    (void)j; (void)i; (void)a; (void)b; (void)c; (void)d;
}
void visco_psv_exact_velocity(int j, int i, float a, float b) {
    (void)j; (void)i; (void)a; (void)b;
}
/* PSV-P-4: the hooks above never record here (the harness runs FD4) */
int visco_psv_exact_hooks_live(void) { return 0; }

static void read_all(FILE *in, void *p, size_t size, size_t n) {
    if (fread(p, size, n, in) != n) { fprintf(stderr, "short input\n"); exit(2); }
}

int main(int argc, char **argv) {
    int nt, si, sj, nrec, k, t, i, j, nd = 3;
    float lam, mu, rho, *source, *data, hc[3] = {0.0f, 9.0f / 8.0f, -1.0f / 24.0f};
    float prof[2] = {1.0f, 1.0f}, zero2[2] = {0.0f, 0.0f};
    int *ri, *rj;
    float **vx, **vy, **sxx, **syy, **sxy, **vxp1, **vyp1, **vxm1, **vym1, **ux, **uy, **uxy, **uyx, **uttx, **utty;
    float **pi, **u, **uipjp, **rh, **absorb, **fipjp, **f, **g, **prip, **prjp, **psi;
    float ***r, ***p, ***q, ***d, ***e, ***dip;
    float bip[2] = {0.0f, 1.0f}, cip[2] = {0.0f, 1.0f};
    FILE *in, *out;
    if (argc != 3) return 2;
    FP = stderr;
    in = fopen(argv[1], "rb");
    if (!in) return 2;
    read_all(in, &NX, sizeof(int), 1); read_all(in, &NY, sizeof(int), 1);
    read_all(in, &nt, sizeof(int), 1); read_all(in, &si, sizeof(int), 1);
    read_all(in, &sj, sizeof(int), 1); read_all(in, &nrec, sizeof(int), 1);
    read_all(in, &DH, sizeof(float), 1); read_all(in, &DT, sizeof(float), 1);
    read_all(in, &lam, sizeof(float), 1); read_all(in, &mu, sizeof(float), 1);
    read_all(in, &rho, sizeof(float), 1);
    source = malloc(sizeof(float) * nt);
    ri = malloc(sizeof(int) * nrec); rj = malloc(sizeof(int) * nrec);
    read_all(in, source, sizeof(float), nt);
    read_all(in, ri, sizeof(int), nrec); read_all(in, rj, sizeof(int), nrec);
    fclose(in);
#define M() matrix(-nd + 1, NY + nd, -nd + 1, NX + nd)
#define T() f3tensor(-nd + 1, NY + nd, -nd + 1, NX + nd, 1, 1)
    vx = M(); vy = M(); sxx = M(); syy = M(); sxy = M(); vxp1 = M(); vyp1 = M();
    vxm1 = M(); vym1 = M(); ux = M(); uy = M(); uxy = M(); uyx = M(); uttx = M(); utty = M();
    pi = M(); u = M(); uipjp = M(); rh = M(); absorb = M(); fipjp = M(); f = M(); g = M();
    prip = M(); prjp = M(); psi = M();
    r = T(); p = T(); q = T(); d = T(); e = T(); dip = T();
    for (j = -nd + 1; j <= NY + nd; ++j) for (i = -nd + 1; i <= NX + nd; ++i) {
        vx[j][i] = vy[j][i] = sxx[j][i] = syy[j][i] = sxy[j][i] = 0.0f;
        vxp1[j][i] = vyp1[j][i] = vxm1[j][i] = vym1[j][i] = 0.0f;
        ux[j][i] = uy[j][i] = uxy[j][i] = uyx[j][i] = uttx[j][i] = utty[j][i] = 0.0f;
        absorb[j][i] = psi[j][i] = 0.0f;
        r[j][i][1] = p[j][i][1] = q[j][i][1] = d[j][i][1] = e[j][i][1] = dip[j][i][1] = 0.0f;
        f[j][i] = mu * DT;
        g[j][i] = (lam + 2.0f * mu) * DT;
        fipjp[j][i] = mu * DT;
        prip[j][i] = prjp[j][i] = 1.0f / rho;
        pi[j][i] = u[j][i] = uipjp[j][i] = rh[j][i] = 0.0f;
    }
    data = calloc((size_t)nt * nrec * 2, sizeof(float));
    for (t = 1; t <= nt; ++t) {
        update_v_PML_PSV(1, NX, 1, NY, t, vx, vxp1, vxm1, vy, vyp1, vym1, uttx, utty,
                         sxx, syy, sxy, prip, prjp, NULL, NULL, NULL, 0, absorb, hc, 0, 0,
                         prof, zero2, prof, prof, zero2, prof, prof, zero2, prof, prof,
                         zero2, prof, psi, psi, psi, psi, 0);
        for (k = 0; k < nrec; ++k) {
            data[((size_t)(t - 1) * nrec + k) * 2] = vx[rj[k]][ri[k]];
            data[((size_t)(t - 1) * nrec + k) * 2 + 1] = vy[rj[k]][ri[k]];
        }
        visco_psv_exact_surface_ghosts(vx, vy, q, f, g, d, e, bip, cip, psi, psi,
                                       prof, zero2, prof, prof, zero2, prof, hc);
        update_s_visc_PML_PSV(1, NX, 1, NY, NX, NY, vx, vy, ux, uy, uxy, uyx, sxx, syy, sxy,
                              pi, u, uipjp, rh, hc, 0, r, p, q, fipjp, f, g, bip, bip, cip,
                              cip, d, e, dip, prof, zero2, prof, prof, zero2, prof, prof,
                              zero2, prof, prof, zero2, prof, psi, psi, psi, psi, 2);
        sxx[sj][si] += source[t - 1];
        syy[sj][si] += source[t - 1];
        visco_psv_exact_surface_stress(syy, sxy);
    }
    out = fopen(argv[2], "wb");
    if (!out || fwrite(data, sizeof(float), (size_t)nt * nrec * 2, out) != (size_t)nt * nrec * 2)
        return 3;
    fclose(out);
    printf("PSV_P3_M9_LIMIT_DONE nt=%d nrec=%d\n", nt, nrec);
    return 0;
}
