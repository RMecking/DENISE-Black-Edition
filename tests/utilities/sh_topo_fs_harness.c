/* SH-TOPO-FS-01 harness: plan of a soil mask, dot-product tests of the
 * velocity and stress surface maps against their transposes, and the
 * classification of every node and stress location.
 *
 * usage: sh_topo_fs_harness MASK NX NY FDORDER FW SEED
 * prints one JSON object; a rejected mask aborts through err(). */

#include "fd.h"

int SH_TOPO_FS = 1;
char SH_TOPO_FS_FILE[STRING_SIZE2];
int NX, NY, FDORDER, FW, MYID = 0, NPROCX = 1, NPROCY = 1;
FILE *FP;

static unsigned long long state = 88172645463325252ULL;

static float uniform(void) {
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return (float)((double)(state >> 11) / 9007199254740992.0 * 2.0 - 1.0);
}

static float **field(int nd) {
    float **f = matrix(-nd + 1, NY + nd, -nd + 1, NX + nd);
    int i, j;
    for (j = -nd + 1; j <= NY + nd; j++)
        for (i = -nd + 1; i <= NX + nd; i++) f[j][i] = uniform();
    return f;
}

static void copy(float **dst, float **src, int nd) {
    int i, j;
    for (j = -nd + 1; j <= NY + nd; j++)
        for (i = -nd + 1; i <= NX + nd; i++) dst[j][i] = src[j][i];
}

static double dot(float **a, float **b, int nd) {
    double s = 0.0;
    int i, j;
    for (j = -nd + 1; j <= NY + nd; j++)
        for (i = -nd + 1; i <= NX + nd; i++) s += (double)a[j][i] * (double)b[j][i];
    return s;
}

static double rel(double a, double b) {
    double m = fabs(a) > fabs(b) ? fabs(a) : fabs(b);
    return m > 0.0 ? fabs(a - b) / m : 0.0;
}

int main(int argc, char **argv) {
    int nd, i, j, changed_soil = 0, air = 0;
    unsigned long long seed;
    float **x, **y, **vx, **x2, **y2, **sx_x, **sy_x, **sx_y, **sy_y;
    float **sx_x0, **sy_x0, **sx_y0, **sy_y0;
    double lhs, rhs, lhs_s, rhs_s;

    MPI_Init(&argc, &argv);
    FP = stdout;
    if (argc != 7) { fprintf(stderr, "usage\n"); MPI_Abort(MPI_COMM_WORLD, 2); }
    snprintf(SH_TOPO_FS_FILE, sizeof(SH_TOPO_FS_FILE), "%s", argv[1]);
    NX = atoi(argv[2]); NY = atoi(argv[3]); FDORDER = atoi(argv[4]); FW = atoi(argv[5]);
    seed = strtoull(argv[6], NULL, 10);
    state ^= seed * 2654435761ULL;
    nd = FDORDER / 2 + 1;

    FP = stderr;   /* plan summary off stdout */
    if (sh_topo_fs_prepare() == NULL) MPI_Abort(MPI_COMM_WORLD, 2);

    /* velocity map: <V x, y> = <x, V^T y> */
    x = field(nd); y = field(nd);
    vx = matrix(-nd + 1, NY + nd, -nd + 1, NX + nd); copy(vx, x, nd);
    sh_topo_fs_velocity(vx);
    y2 = matrix(-nd + 1, NY + nd, -nd + 1, NX + nd); copy(y2, y, nd);
    if (sh_topo_fs_velocity_adjoint(y2, NX, NY, FDORDER) != 0) MPI_Abort(MPI_COMM_WORLD, 4);
    lhs = dot(vx, y, nd); rhs = dot(x, y2, nd);
    /* soil nodes unchanged, air nodes classified */
    for (j = 1; j <= NY; j++)
        for (i = 1; i <= NX; i++) {
            if (sh_topo_fs_is_air(i, j)) air++;
            else if (vx[j][i] != x[j][i]) changed_soil++;
        }
    /* idempotence V(V x) = V x */
    x2 = matrix(-nd + 1, NY + nd, -nd + 1, NX + nd); copy(x2, vx, nd);
    sh_topo_fs_velocity(x2);
    for (j = -nd + 1; j <= NY + nd; j++)
        for (i = -nd + 1; i <= NX + nd; i++)
            if (x2[j][i] != vx[j][i]) changed_soil += 1000000;

    /* stress map */
    sx_x0 = field(nd); sy_x0 = field(nd); sx_y0 = field(nd); sy_y0 = field(nd);
    sx_x = matrix(-nd + 1, NY + nd, -nd + 1, NX + nd); copy(sx_x, sx_x0, nd);
    sy_x = matrix(-nd + 1, NY + nd, -nd + 1, NX + nd); copy(sy_x, sy_x0, nd);
    sx_y = matrix(-nd + 1, NY + nd, -nd + 1, NX + nd); copy(sx_y, sx_y0, nd);
    sy_y = matrix(-nd + 1, NY + nd, -nd + 1, NX + nd); copy(sy_y, sy_y0, nd);
    sh_topo_fs_stress(sx_x, sy_x);
    if (sh_topo_fs_stress_adjoint(sx_y, sy_y, NX, NY, FDORDER) != 0) MPI_Abort(MPI_COMM_WORLD, 4);
    lhs_s = dot(sx_x, sx_y0, nd) + dot(sy_x, sy_y0, nd);
    rhs_s = dot(sx_x0, sx_y, nd) + dot(sy_x0, sy_y, nd);

    printf("{\"velocity_lhs\": %.17e, \"velocity_rhs\": %.17e, \"velocity_rel\": %.6e, "
           "\"stress_lhs\": %.17e, \"stress_rhs\": %.17e, \"stress_rel\": %.6e, "
           "\"air_nodes\": %d, \"soil_changed\": %d}\n",
           lhs, rhs, rel(lhs, rhs), lhs_s, rhs_s, rel(lhs_s, rhs_s), air, changed_soil);
    MPI_Finalize();
    return 0;
}
