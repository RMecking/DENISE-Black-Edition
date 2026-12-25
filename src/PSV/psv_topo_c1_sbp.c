/*------------------------------------------------------------------------
 *  P6-C1-VORWAERTS-01: summation-by-parts operators in eta
 *  (docs/p6_c1_vorwaerts_01_contract.md, section 4).
 *
 *  Interior: Taylor FD4 and cubic interpolation.  Boundary blocks of D and P
 *  (rows 0..3, columns 0..5) and the weights H, Hh; the lower edge is the
 *  mirror image.  Dh and Ph follow from
 *     Hh Dh = -(H D)^T + B,   Hh Ph = (H P)^T,
 *  B = e_{N+1} e_N^T - e_0 e_0^T.  The table is checked against its defining
 *  accuracy conditions in tests/physics/test_psv_topo_c1.py.
 *  ----------------------------------------------------------------------*/

#include "fd.h"
#include "psv_topo_c1.h"

#define RB 4
#define CB 6

static const double WH[RB] = {
	0x1.64fa4fa4fa510p-2, 0x1.3eeeeeeeeeee7p+0, 0x1.c22222222221cp-1, 0x1.06c16c16c16bfp+0};
static const double WHH[CB] = {
	0x1.69de475b71dd2p-2, 0x1.58514bc442052p-2, 0x1.95a301795c12dp+0,
	0x1.39b43038564cdp-1, 0x1.20a219fb1df9dp+0, 0x1.f8a9cf4edba53p-1};
static const double BD[RB][CB] = {
	{-0x1.4bb575f48c67ep+0, 0x1.2820c18ce0b9dp-2, 0x1.ac9bd38cf9c1ap+0,
	 -0x1.1b9f3828d9450p-1, -0x1.ed2389f3e7241p-3, 0x1.042bfaba1ff14p-3},
	{-0x1.38ea531d5ca2ap-1, 0x1.30295d932460ap-2, -0x1.11a86dd8416cep-3,
	 0x1.b9ef105ffaec6p-2, 0x1.98d7e7007247cp-4, -0x1.56962a3187711p-4},
	{0x1.0d6f5d2f4f2b8p-2, -0x1.9b54094bbce85p-1, 0x1.83ca46ba555a4p-3,
	 0x1.70e80f41970eep-3, 0x1.9e4eb6bfafcb9p-4, 0x1.1d2f72e922108p-4},
	{-0x1.22b2958b9fb57p-6, 0x1.d5c579d0c884ap-3, -0x1.2326fe8ee061cp-1,
	 -0x1.0fa9483f2f5a1p-1, 0x1.dbe32f61d9c72p-1, -0x1.56eb25b9f311dp-5}};
static const double BP[RB][CB] = {
	{0x1.091f55892b639p+0, -0x1.164878ac0c8f0p-3, 0x1.89bb67b418e0bp-2,
	 -0x1.b1de50d560fa1p-2, 0x1.3b9d61060cb7cp-4, 0x1.ff13b888ecf8fp-5},
	{0x1.29198f9966ef6p-4, 0x1.0d871c4043e2ep-2, 0x1.3f63ef3f10de0p-1,
	 0x1.09f6e70cbbb6ap-2, -0x1.149e9c2180168p-2, 0x1.a092b380281d4p-5},
	{-0x1.da726d8179850p-3, 0x1.7cbf0964f30c4p-2, 0x1.e991eedfc44e4p-2,
	 0x1.72ecd7e5a1d5ep-5, 0x1.0f8a271b67fc7p-1, -0x1.8d13556efd7d5p-3},
	{0x1.a5a6c37be90f6p-4, -0x1.0e8ff90f67ed0p-2, 0x1.f8cc51844e430p-3,
	 0x1.ca73573007010p-2, 0x1.d5cb1fabb6492p-2, 0x1.103512512962ap-7}};

/* entry of D (deriv = 1) or P (deriv = 0): h rows -> r rows, grid step 1 */
static double entry(int N, int deriv, int j, int m) {
	static const double cd[4] = {1.0 / 24.0, -9.0 / 8.0, 9.0 / 8.0, -1.0 / 24.0};
	static const double cp[4] = {-1.0 / 16.0, 9.0 / 16.0, 9.0 / 16.0, -1.0 / 16.0};
	if (m < 0 || m > N + 1) return 0.0;
	if (j < RB) return m < CB ? (deriv ? BD[j][m] : BP[j][m]) : 0.0;
	if (j > N - RB) {
		int jj = N - j, mm = N + 1 - m;
		return mm < CB ? (deriv ? -BD[jj][mm] : BP[jj][mm]) : 0.0;
	}
	if (m < j - 1 || m > j + 2) return 0.0;
	return deriv ? cd[m - j + 1] : cp[m - j + 1];
}

static double entry_hat(const struct psv_topo_c1 *g, int deriv, int m, int j) {
	double v;
	if (j < 0 || j > g->N) return 0.0;
	v = g->H[j] * entry(g->N, deriv, j, m);
	if (deriv) {
		v = -v;
		if (m == g->N + 1 && j == g->N) v += 1.0;
		if (m == 0 && j == 0) v -= 1.0;
	}
	return v / g->Hh[m];
}

/* kind: 0 D, 1 Dh, 2 P, 3 Ph, 4 Dm, 5 Dhm */
static void build(const struct psv_topo_c1 *g, struct psv_c1_op *op, int kind) {
	int N = g->N, k, c, hat = (kind == 1 || kind == 3 || kind == 5);
	double scale = (kind == 2 || kind == 3) ? 1.0 : 1.0 / g->dh;
	op->nrow = hat ? N + 2 : N + 1;
	op->first = (int *)malloc((size_t)op->nrow * sizeof(int));
	op->len = (int *)malloc((size_t)op->nrow * sizeof(int));
	op->v = malloc((size_t)op->nrow * sizeof(*op->v));
	if (!op->first || !op->len || !op->v) err(" PSV_TOPO_C1: allocation of the SBP operators failed. ");
	for (k = 0; k < op->nrow; k++) {
		int lo = -1, hi = -1;
		double row[2 * PSV_C1_WIDTH + 1];
		for (c = k - PSV_C1_WIDTH; c <= k + PSV_C1_WIDTH; c++) {
			double v = hat ? entry_hat(g, kind != 3, k, c) : entry(N, kind != 2, k, c);
			if (kind == 4) {        /* D - H^-1 B^T */
				if (k == N && c == N + 1) v -= 1.0 / g->H[N];
				if (k == 0 && c == 0) v += 1.0 / g->H[0];
			}
			if (kind == 5) {        /* Dh - Hh^-1 B */
				if (k == N + 1 && c == N) v -= 1.0 / g->Hh[N + 1];
				if (k == 0 && c == 0) v += 1.0 / g->Hh[0];
			}
			row[c - k + PSV_C1_WIDTH] = v;
			if (v != 0.0) { if (lo < 0) lo = c; hi = c; }
		}
		if (lo < 0 || hi - lo + 1 > PSV_C1_WIDTH) err(" PSV_TOPO_C1: SBP operator row exceeds its storage. ");
		op->first[k] = lo;
		op->len[k] = hi - lo + 1;
		for (c = lo; c <= hi; c++) op->v[k][c - lo] = scale * row[c - k + PSV_C1_WIDTH];
	}
}

void psv_c1_sbp_build(struct psv_topo_c1 *g) {
	int N = g->N, k;
	if (N < 2 * (CB + 2)) err(" PSV_TOPO_C1: NY is too small for the boundary blocks (at least 17 rows). ");
	g->H = (double *)malloc((size_t)(N + 1) * sizeof(double));
	g->Hh = (double *)malloc((size_t)(N + 2) * sizeof(double));
	if (!g->H || !g->Hh) err(" PSV_TOPO_C1: allocation of the SBP weights failed. ");
	for (k = 0; k <= N; k++) g->H[k] = 1.0;
	for (k = 0; k <= N + 1; k++) g->Hh[k] = 1.0;
	for (k = 0; k < RB; k++) g->H[k] = g->H[N - k] = WH[k];
	for (k = 0; k < CB; k++) g->Hh[k] = g->Hh[N + 1 - k] = WHH[k];
	build(g, &g->D, 0);
	build(g, &g->Dh, 1);
	build(g, &g->P, 2);
	build(g, &g->Ph, 3);
	build(g, &g->Dm, 4);
	build(g, &g->Dhm, 5);
}

static void drop(struct psv_c1_op *op) { free(op->first); free(op->len); free(op->v); }

void psv_c1_sbp_free(struct psv_topo_c1 *g) {
	free(g->H); free(g->Hh);
	drop(&g->D); drop(&g->Dh); drop(&g->P); drop(&g->Ph); drop(&g->Dm); drop(&g->Dhm);
}
