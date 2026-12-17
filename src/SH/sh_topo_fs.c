/* SH-TOPO-FS-01: traction-free staircase surface of the exact viscoelastic
 * SH path from a 0/1 soil mask (docs/sh_topo_fs_01_contract.md).
 *
 * The surface lies on the stress locations between a soil and an air node:
 * horizontal faces on syz, vertical faces on sxz.  After the velocity
 * exchange the velocity map V writes even mirrors of soil velocities into the
 * air nodes the soil stencils read (corner rule: smallest mirror index, equal
 * weights on a tie) and zeroes every other air node; after the stress update
 * the stress map S zeroes the surface locations, writes odd mirrors and zeroes
 * every other air-air location.  Both are single-pass linear maps whose
 * sources are soil values; sh_topo_fs_*_adjoint are their exact transposes.
 * For a flat mask the maps are those of FREE_SURF shifted by t - 1 rows.
 *
 * One subdomain per shot (NPROCX = NPROCY = 1): local and global indices
 * coincide. */

#include "fd.h"
#include "denise_cuda_sh.h"   /* struct dsh_topo (plain C, no CUDA dependency) */

#define SH_TOPO_FS_MAX_SOURCES 3

struct sh_topo_fs_plan {
    int nx, ny, h;
    int *top;                      /* t(i), i = 1..nx */
    /* velocity mirrors: node, number of sources, sources, weights */
    int nvm, *vm_j, *vm_i, *vm_n, *vm_sj, *vm_si;
    float *vm_w;
    int nvz, *vz_j, *vz_i;         /* air nodes set to 0 */
    /* stress mirrors (odd) and zero sets, per component */
    int nxm, *xm_j, *xm_i, *xm_sj, *xm_si;
    int nxz, *xz_j, *xz_i;
    int nym, *ym_j, *ym_i, *ym_sj, *ym_si;
    int nyz, *yz_j, *yz_i;
    int faces_v, ties;
};

static struct sh_topo_fs_plan *sh_topo_plan = NULL;

static void topo_fail(const char *what, int i, int j) {
    char message[STRING_SIZE2 + 160];
    extern char SH_TOPO_FS_FILE[STRING_SIZE2];
    snprintf(message, sizeof(message),
             " SH-TOPO-FS-01 soil mask %s rejected: %s (node x %d, y %d, 1-based). ",
             SH_TOPO_FS_FILE, what, i, j);
    err(message);
}

static int *ivec(int n) {
    int *p = (int *)calloc((size_t)(n > 0 ? n : 1), sizeof(int));
    if (p == NULL) err(" SH-TOPO-FS-01: memory allocation failed. ");
    return p;
}

/* soil(i, j) on the owned grid; outside 1..nx the row continues with its
 * edge value (no face at the domain edge), outside 1..ny rows are air above
 * and soil below. */
static int soil_at(const struct sh_topo_fs_plan *p, int i, int j) {
    if (i < 1) i = 1;
    if (i > p->nx) i = p->nx;
    return j >= p->top[i];
}

static float **read_mask(const char *file, int nx, int ny) {
    FILE *fp;
    float **m, v;
    long size = -1;
    int i, j;

    fp = fopen(file, "rb");
    if (fp == NULL) topo_fail("the file is missing or cannot be read", 0, 0);
    if ((fseek(fp, 0L, SEEK_END) != 0) || ((size = ftell(fp)) < 0)) {
        fclose(fp);
        topo_fail("the file size cannot be determined", 0, 0);
    }
    if (size != (long)nx * (long)ny * (long)sizeof(float)) {
        fclose(fp);
        topo_fail("the file does not hold exactly NX x NY float32 values", 0, 0);
    }
    rewind(fp);
    m = matrix(1, ny, 1, nx);
    for (i = 1; i <= nx; i++) {
        for (j = 1; j <= ny; j++) {
            if (fread(&v, sizeof(float), 1, fp) != 1) {
                fclose(fp);
                topo_fail("the file cannot be read", i, j);
            }
            if ((v != 0.0f) && (v != 1.0f)) {
                fclose(fp);
                topo_fail("a value is not exactly 0 or 1", i, j);
            }
            m[j][i] = v;
        }
    }
    fclose(fp);
    return m;
}

/* nearest soil node left (dir -1) or right (dir +1) of air node (i, j) in its
 * row, within h nodes; returns its x index or 0. */
static int face_source_base(const struct sh_topo_fs_plan *p, int i, int j, int dir) {
    int k, ii;
    for (k = 1; k <= p->h; k++) {
        ii = i + dir * k;
        if ((ii < 1) || (ii > p->nx)) return 0;
        if (soil_at(p, ii, j)) return ii;
    }
    return 0;
}

static void build_plan(struct sh_topo_fs_plan *p, float **mask) {
    int i, j, k, n, h = p->h, nx = p->nx, ny = p->ny;
    int run_start, run_soil, kmin, cand_n, ii, base, total;
    int cand_k[SH_TOPO_FS_MAX_SOURCES], cand_sj[SH_TOPO_FS_MAX_SOURCES];
    int cand_si[SH_TOPO_FS_MAX_SOURCES];
    int **xclass, **yclass;    /* 0 soil-soil, 1 surface, 2 air-air, 3 mirror */
    extern int FW;

    /* height function and its range */
    for (i = 1; i <= nx; i++) {
        p->top[i] = 0;
        for (j = 1; j <= ny; j++) {
            if (mask[j][i] == 1.0f) { p->top[i] = j; break; }
        }
        if (p->top[i] == 0) topo_fail("a column has no soil node", i, ny);
        for (j = p->top[i]; j <= ny; j++)
            if (mask[j][i] != 1.0f)
                topo_fail("air below soil: the mask is not a height function", i, j);
        if (p->top[i] < FW + h + 1)
            topo_fail("soil or a mirror node in the top CPML (t < FW + h + 1)", i, p->top[i]);
        if (p->top[i] > ny - FW - h)
            topo_fail("soil starts too close to the bottom CPML (t > NY - FW - h)", i, p->top[i]);
    }

    /* row runs: air runs between two soil runs >= 2h - 1, soil runs that end at
     * a vertical face >= h, mirrors inside 1..nx */
    for (j = 1; j <= ny; j++) {
        i = 1;
        while (i <= nx) {
            run_start = i;
            run_soil = soil_at(p, i, j);
            while ((i <= nx) && (soil_at(p, i, j) == run_soil)) i++;
            n = i - run_start;                  /* run covers run_start..i-1 */
            if ((run_start == 1) && (i > nx)) continue;   /* whole row */
            if (run_soil) {
                if (n < h) topo_fail("a soil run that ends at a vertical face is narrower than h nodes", run_start, j);
            } else {
                if ((run_start > 1) && (i <= nx) && (n < 2 * h - 1))
                    topo_fail("an air run between two soil runs is narrower than 2h - 1 nodes", run_start, j);
                if ((run_start == 1) && (n < h))
                    topo_fail("a vertical face is closer than h nodes to the left edge", run_start, j);
                if ((i > nx) && (n < h))
                    topo_fail("a vertical face is closer than h nodes to the right edge", i - 1, j);
            }
        }
    }

    /* velocity mirrors: candidates from the column face and the two row faces */
    total = 0;
    for (j = 1; j <= ny; j++)
        for (i = 1; i <= nx; i++)
            if (!soil_at(p, i, j)) total++;
    p->vm_j = ivec(total); p->vm_i = ivec(total); p->vm_n = ivec(total);
    p->vm_sj = ivec(SH_TOPO_FS_MAX_SOURCES * total);
    p->vm_si = ivec(SH_TOPO_FS_MAX_SOURCES * total);
    p->vm_w = (float *)calloc((size_t)(SH_TOPO_FS_MAX_SOURCES * total + 1), sizeof(float));
    p->vz_j = ivec(total); p->vz_i = ivec(total);
    if (p->vm_w == NULL) err(" SH-TOPO-FS-01: memory allocation failed. ");
    p->nvm = p->nvz = p->ties = 0;
    for (j = 1; j <= ny; j++) {
        for (i = 1; i <= nx; i++) {
            if (soil_at(p, i, j)) continue;
            cand_n = 0;
            k = p->top[i] - j;                  /* column face at t - 1/2 */
            if (k <= h) {
                cand_k[cand_n] = k; cand_sj[cand_n] = p->top[i] - 1 + k;
                cand_si[cand_n] = i; cand_n++;
            }
            base = face_source_base(p, i, j, -1);  /* soil on the left */
            if (base > 0) {
                k = i - base;
                cand_k[cand_n] = k; cand_sj[cand_n] = j; cand_si[cand_n] = base + 1 - k;
                cand_n++;
            }
            base = face_source_base(p, i, j, +1);  /* soil on the right */
            if (base > 0) {
                k = base - i;
                cand_k[cand_n] = k; cand_sj[cand_n] = j; cand_si[cand_n] = base - 1 + k;
                cand_n++;
            }
            if (cand_n == 0) {
                p->vz_j[p->nvz] = j; p->vz_i[p->nvz] = i; p->nvz++;
                continue;
            }
            kmin = cand_k[0];
            for (n = 1; n < cand_n; n++) if (cand_k[n] < kmin) kmin = cand_k[n];
            p->vm_j[p->nvm] = j; p->vm_i[p->nvm] = i; p->vm_n[p->nvm] = 0;
            for (n = 0; n < cand_n; n++) {
                if (cand_k[n] != kmin) continue;
                ii = SH_TOPO_FS_MAX_SOURCES * p->nvm + p->vm_n[p->nvm];
                if ((cand_si[n] < 1) || (cand_si[n] > nx) || (cand_sj[n] > ny) ||
                        !soil_at(p, cand_si[n], cand_sj[n]))
                    topo_fail("a velocity mirror source is not a soil node", i, j);
                p->vm_sj[ii] = cand_sj[n]; p->vm_si[ii] = cand_si[n];
                p->vm_n[p->nvm]++;
            }
            for (n = 0; n < p->vm_n[p->nvm]; n++)
                p->vm_w[SH_TOPO_FS_MAX_SOURCES * p->nvm + n] =
                        (p->vm_n[p->nvm] == 1) ? 1.0f :
                        ((p->vm_n[p->nvm] == 2) ? 0.5f : (float)(1.0 / 3.0));
            if (p->vm_n[p->nvm] > 1) p->ties++;
            p->nvm++;
        }
    }

    /* stress locations: classes, then odd mirrors (classes checked) */
    xclass = imatrix(1, ny, 1, nx);
    yclass = imatrix(1, ny, 1, nx);
    for (j = 1; j <= ny; j++) {
        for (i = 1; i <= nx; i++) {
            int a = soil_at(p, i, j), b = soil_at(p, i + 1, j), c = soil_at(p, i, j + 1);
            xclass[j][i] = (a && b) ? 0 : ((a != b) ? 1 : 2);
            yclass[j][i] = (a && c) ? 0 : ((a != c) ? 1 : 2);
        }
    }
    n = 0;
    for (j = 1; j <= ny; j++)
        for (i = 1; i <= nx; i++)
            if (xclass[j][i] == 1) n++;
    n = n * (h - 1);
    p->xm_j = ivec(n); p->xm_i = ivec(n); p->xm_sj = ivec(n); p->xm_si = ivec(n);
    p->ym_j = ivec(h * nx); p->ym_i = ivec(h * nx);
    p->ym_sj = ivec(h * nx); p->ym_si = ivec(h * nx);
    p->nxm = p->nym = p->faces_v = 0;
    for (j = 1; j <= ny; j++) {
        for (i = 1; i <= nx; i++) {
            int dir, src, dst;
            if (xclass[j][i] != 1) continue;
            p->faces_v++;
            dir = soil_at(p, i, j) ? +1 : -1;   /* side of the air */
            for (k = 1; k < h; k++) {
                dst = (dir > 0) ? i + k : i - k;
                src = (dir > 0) ? i - k : i + k;
                if ((dst < 1) || (dst > nx) || (src < 1) || (src > nx))
                    topo_fail("an sxz mirror leaves the grid", i, j);
                if (xclass[j][dst] != 2)
                    topo_fail("an sxz mirror reaches soil, a face or another mirror", dst, j);
                if (xclass[j][src] != 0)
                    topo_fail("an sxz mirror source is not between two soil nodes", src, j);
                xclass[j][dst] = 3;
                p->xm_j[p->nxm] = j; p->xm_i[p->nxm] = dst;
                p->xm_sj[p->nxm] = j; p->xm_si[p->nxm] = src; p->nxm++;
            }
        }
    }
    for (i = 1; i <= nx; i++) {
        int t = p->top[i];
        for (k = 1; k < h; k++) {
            if (yclass[t - 1 - k][i] != 2) topo_fail("an syz mirror is not between two air nodes", i, t - 1 - k);
            if (yclass[t - 1 + k][i] != 0) topo_fail("an syz mirror source is not between two soil nodes", i, t - 1 + k);
            yclass[t - 1 - k][i] = 3;
            p->ym_j[p->nym] = t - 1 - k; p->ym_i[p->nym] = i;
            p->ym_sj[p->nym] = t - 1 + k; p->ym_si[p->nym] = i; p->nym++;
        }
    }
    n = 0; k = 0;
    for (j = 1; j <= ny; j++)
        for (i = 1; i <= nx; i++) {
            if ((xclass[j][i] == 1) || (xclass[j][i] == 2)) n++;
            if ((yclass[j][i] == 1) || (yclass[j][i] == 2)) k++;
        }
    p->xz_j = ivec(n); p->xz_i = ivec(n); p->yz_j = ivec(k); p->yz_i = ivec(k);
    p->nxz = p->nyz = 0;
    for (j = 1; j <= ny; j++)
        for (i = 1; i <= nx; i++) {
            if ((xclass[j][i] == 1) || (xclass[j][i] == 2)) {
                p->xz_j[p->nxz] = j; p->xz_i[p->nxz] = i; p->nxz++;
            }
            if ((yclass[j][i] == 1) || (yclass[j][i] == 2)) {
                p->yz_j[p->nyz] = j; p->yz_i[p->nyz] = i; p->nyz++;
            }
        }
    free_imatrix(xclass, 1, ny, 1, nx);
    free_imatrix(yclass, 1, ny, 1, nx);
}

/* Builds the plan once (first call); later calls only return it. */
const struct sh_topo_fs_plan *sh_topo_fs_prepare(void) {
    extern int SH_TOPO_FS, NX, NY, FDORDER, MYID, NPROCX, NPROCY;
    extern char SH_TOPO_FS_FILE[STRING_SIZE2];
    extern FILE *FP;
    struct sh_topo_fs_plan *p;
    float **mask;
    int i, tmin, tmax;

    if (!SH_TOPO_FS) return NULL;
    if (sh_topo_plan != NULL) return sh_topo_plan;
    if ((NPROCX != 1) || (NPROCY != 1))
        err(" SH-TOPO-FS-01 needs NPROCX = NPROCY = 1. ");
    p = (struct sh_topo_fs_plan *)calloc(1, sizeof(*p));
    if (p == NULL) err(" SH-TOPO-FS-01: memory allocation failed. ");
    p->nx = NX; p->ny = NY; p->h = FDORDER / 2;
    p->top = ivec(NX + 1);
    mask = read_mask(SH_TOPO_FS_FILE, NX, NY);
    build_plan(p, mask);
    free_matrix(mask, 1, NY, 1, NX);
    tmin = tmax = p->top[1];
    for (i = 2; i <= NX; i++) {
        if (p->top[i] < tmin) tmin = p->top[i];
        if (p->top[i] > tmax) tmax = p->top[i];
    }
    if (MYID == 0) {
        fprintf(FP, "\n SH-TOPO-FS-01: staircase free surface from %s: first soil row %d..%d, "
                "%d vertical face locations, %d velocity mirrors (%d corner ties), "
                "%d sxz and %d syz mirrors.\n", SH_TOPO_FS_FILE, tmin, tmax, p->faces_v,
                p->nvm, p->ties, p->nxm, p->nym);
    }
    sh_topo_plan = p;
    return p;
}

/* Every source and receiver must lie on a soil node (local = global indices). */
void sh_topo_fs_check_points(float **srcpos_loc, int nsrc_loc, int **recpos_loc, int ntr) {
    const struct sh_topo_fs_plan *p = sh_topo_fs_prepare();
    int l, i, j;
    if (p == NULL) return;
    for (l = 1; l <= nsrc_loc; l++) {
        i = (int)srcpos_loc[1][l]; j = (int)srcpos_loc[2][l];
        if ((i < 1) || (i > p->nx) || (j < 1) || (j > p->ny) || !soil_at(p, i, j))
            topo_fail("a source lies on an air node", i, j);
    }
    if (recpos_loc == NULL) return;
    for (l = 1; l <= ntr; l++) {
        i = recpos_loc[1][l]; j = recpos_loc[2][l];
        if ((i < 1) || (i > p->nx) || (j < 1) || (j > p->ny) || !soil_at(p, i, j))
            topo_fail("a receiver lies on an air node", i, j);
    }
}

/* Shot check of the forward (src/SH/sh_visc.c): the legacy adjoint run
 * (mode 1) has no staircase surface; sources and receivers on soil. */
void sh_topo_fs_check_shot(int mode, float **srcpos_loc, int nsrc_loc, int **recpos_loc, int ntr) {
    extern int SH_TOPO_FS;
    if (!SH_TOPO_FS) return;
    if (mode == 1)
        err(" SH-TOPO-FS-01: the legacy SH adjoint run (mode 1) has no staircase surface; only the exact viscoelastic SH FWI is supported. ");
    sh_topo_fs_check_points(srcpos_loc, nsrc_loc, recpos_loc, ntr);
}

/* 1 if node (i, j) of the owned grid is air (0 without the switch). */
int sh_topo_fs_is_air(int i, int j) {
    const struct sh_topo_fs_plan *p = sh_topo_fs_prepare();
    if (p == NULL) return 0;
    return !soil_at(p, i, j);
}

/* ---- forward maps ---- */

void sh_topo_fs_velocity(float **vz) {
    const struct sh_topo_fs_plan *p = sh_topo_fs_prepare();
    int m, n, base;
    float v;
    if (p == NULL) return;
    for (m = 0; m < p->nvm; m++) {
        base = SH_TOPO_FS_MAX_SOURCES * m;
        if (p->vm_n[m] == 1) {
            vz[p->vm_j[m]][p->vm_i[m]] = vz[p->vm_sj[base]][p->vm_si[base]];
        } else {
            v = p->vm_w[base] * vz[p->vm_sj[base]][p->vm_si[base]];
            for (n = 1; n < p->vm_n[m]; n++)
                v += p->vm_w[base + n] * vz[p->vm_sj[base + n]][p->vm_si[base + n]];
            vz[p->vm_j[m]][p->vm_i[m]] = v;
        }
    }
    for (m = 0; m < p->nvz; m++) vz[p->vz_j[m]][p->vz_i[m]] = 0.0f;
}

void sh_topo_fs_stress(float **sxz, float **syz) {
    const struct sh_topo_fs_plan *p = sh_topo_fs_prepare();
    int m;
    if (p == NULL) return;
    for (m = 0; m < p->nxz; m++) sxz[p->xz_j[m]][p->xz_i[m]] = 0.0f;
    for (m = 0; m < p->nyz; m++) syz[p->yz_j[m]][p->yz_i[m]] = 0.0f;
    for (m = 0; m < p->nxm; m++)
        sxz[p->xm_j[m]][p->xm_i[m]] = -sxz[p->xm_sj[m]][p->xm_si[m]];
    for (m = 0; m < p->nym; m++)
        syz[p->ym_j[m]][p->ym_i[m]] = -syz[p->ym_sj[m]][p->ym_si[m]];
}

/* ---- exact transposes (reverse step); 0 on success ---- */

static int plan_matches(const struct sh_topo_fs_plan *p, int nx, int ny, int fdorder) {
    return (p->nx == nx) && (p->ny == ny) && (p->h == fdorder / 2);
}

int sh_topo_fs_stress_adjoint(float **bar_sxz, float **bar_syz, int nx, int ny, int fdorder) {
    const struct sh_topo_fs_plan *p = sh_topo_fs_prepare();
    int m;
    if (p == NULL) return 0;
    if (!plan_matches(p, nx, ny, fdorder)) return -1;
    for (m = 0; m < p->nxm; m++)
        bar_sxz[p->xm_sj[m]][p->xm_si[m]] -= bar_sxz[p->xm_j[m]][p->xm_i[m]];
    for (m = 0; m < p->nym; m++)
        bar_syz[p->ym_sj[m]][p->ym_si[m]] -= bar_syz[p->ym_j[m]][p->ym_i[m]];
    for (m = 0; m < p->nxm; m++) bar_sxz[p->xm_j[m]][p->xm_i[m]] = 0.0f;
    for (m = 0; m < p->nym; m++) bar_syz[p->ym_j[m]][p->ym_i[m]] = 0.0f;
    for (m = 0; m < p->nxz; m++) bar_sxz[p->xz_j[m]][p->xz_i[m]] = 0.0f;
    for (m = 0; m < p->nyz; m++) bar_syz[p->yz_j[m]][p->yz_i[m]] = 0.0f;
    return 0;
}

int sh_topo_fs_velocity_adjoint(float **bar_vz, int nx, int ny, int fdorder) {
    const struct sh_topo_fs_plan *p = sh_topo_fs_prepare();
    int m, n, base;
    float g;
    if (p == NULL) return 0;
    if (!plan_matches(p, nx, ny, fdorder)) return -1;
    for (m = 0; m < p->nvm; m++) {
        base = SH_TOPO_FS_MAX_SOURCES * m;
        g = bar_vz[p->vm_j[m]][p->vm_i[m]];
        if (p->vm_n[m] == 1) {
            bar_vz[p->vm_sj[base]][p->vm_si[base]] += g;
        } else {
            for (n = 0; n < p->vm_n[m]; n++)
                bar_vz[p->vm_sj[base + n]][p->vm_si[base + n]] += p->vm_w[base + n] * g;
        }
        bar_vz[p->vm_j[m]][p->vm_i[m]] = 0.0f;
    }
    for (m = 0; m < p->nvz; m++) bar_vz[p->vz_j[m]][p->vz_i[m]] = 0.0f;
    return 0;
}

/* ---- stage 3b: the lists for the CUDA path, in the order used above ---- */

int sh_topo_fs_lists(struct dsh_topo *t) {
    const struct sh_topo_fs_plan *p = sh_topo_fs_prepare();
    if (p == NULL) return 0;
    memset(t, 0, sizeof(*t));
    t->nvm = p->nvm; t->vm_j = p->vm_j; t->vm_i = p->vm_i; t->vm_n = p->vm_n;
    t->vm_sj = p->vm_sj; t->vm_si = p->vm_si; t->vm_w = p->vm_w;
    t->nvz = p->nvz; t->vz_j = p->vz_j; t->vz_i = p->vz_i;
    t->nxz = p->nxz; t->xz_j = p->xz_j; t->xz_i = p->xz_i;
    t->nyz = p->nyz; t->yz_j = p->yz_j; t->yz_i = p->yz_i;
    t->nxm = p->nxm; t->xm_j = p->xm_j; t->xm_i = p->xm_i; t->xm_sj = p->xm_sj; t->xm_si = p->xm_si;
    t->nym = p->nym; t->ym_j = p->ym_j; t->ym_i = p->ym_i; t->ym_sj = p->ym_sj; t->ym_si = p->ym_si;
    return 1;
}
