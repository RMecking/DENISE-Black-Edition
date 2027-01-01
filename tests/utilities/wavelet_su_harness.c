/* Calls src/wavelet_su.c.  fmatrix puts a guard value behind the last element,
 * free_matrix checks it.  Arguments: signal file prefix, nsrc, ns. */
#include "fd.h"

char SIGNAL_FILE[STRING_SIZE];
static const float GUARD = -12345.5f;

void err(char text[]) { printf("ERROR %s\n", text); exit(3); }

float **fmatrix(int nrl, int nrh, int ncl, int nch) {
    int i, rows = nrh - nrl + 1, columns = nch - ncl + 1;
    float **m = malloc(rows * sizeof(float *)), *block = calloc((size_t)rows * columns + 1, sizeof(float));
    for (i = 0; i < rows; i++) m[i] = block + (size_t)i * columns - ncl;
    block[(size_t)rows * columns] = GUARD;
    return m - nrl;
}

void free_matrix(float **m, int nrl, int nrh, int ncl, int nch) {
    printf("guard %s\n", m[nrh][nch + 1] == GUARD ? "intact" : "overwritten");
    free(&m[nrl][ncl]);
    free(m + nrl);
}

int main(int argc, char **argv) {
    int nsrc = atoi(argv[2]), ns = atoi(argv[3]), i, j;
    float **section = fmatrix(1, nsrc, 1, ns), **position = fmatrix(1, 8, 1, nsrc);
    (void)argc;
    strcpy(SIGNAL_FILE, argv[1]);
    for (i = 1; i <= nsrc; i++) position[3][i] = i;
    wavelet_su(1, section, nsrc, ns, nsrc, position);
    for (i = 1; i <= nsrc; i++)
        for (j = 1; j <= ns; j++) printf("value %d %d %.9g\n", i, j, section[i][j]);
    return 0;
}
