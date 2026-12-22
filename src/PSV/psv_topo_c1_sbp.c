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
	0x1.64fa4fa4fa4fap-2, 0x1.3eeeeeeeeeeefp+0, 0x1.c222222222222p-1, 0x1.06c16c16c16c1p+0};
static const double WHH[CB] = {
	0x1.cb12ab592fbccp-2, 0x1.2fded091c4049p-3, 0x1.b68af0e870a3ep+0,
	0x1.36abf458df7e6p-1, 0x1.13f97a8b418a8p+0, 0x1.0165157759a2cp+0};
static const double BD[RB][CB] = {
	{-0x1.1353bcb82b254p+0, 0x1.b6ce667defcc2p-3, 0x1.26e6150ca76ffp+0,
	 -0x1.16667768598afp-2, 0x1.2129a8c00b768p-4, -0x1.6e521d62498c4p-4},
	{-0x1.360beab5cdde1p-1, 0x1.ddd32a37f07c7p-5, 0x1.a1cd34f4e3849p-2,
	 0x1.8eeb644d97299p-3, -0x1.f3455f8ff461cp-4, 0x1.0faf83b3aebbbp-4},
	{0x1.7dd4b9eb72286p-4, -0x1.0174a77fb0affp-2, -0x1.280679d7f9c4ep-1,
	 0x1.0493fd033b042p-1, 0x1.361a33d8d0e70p-2, -0x1.34d704a9fcf65p-4},
	{0x1.7a5186c85794ep-5, 0x1.26093676d00a3p-4, -0x1.90a5b55dbfcd6p-2,
	 -0x1.3dc2792317733p-1, 0x1.d711f92f0defep-1, -0x1.ac5c930ec2326p-6}};
static const double BP[RB][CB] = {
	{0x1.f05f5d93f59eep-2, 0x1.23d62f8515139p-2, 0x1.b2e6e0e23b1bap-2,
	 0x1.d88607e62c6abp-7, -0x1.fd0b994ce6e5bp-4, -0x1.5a76df9cf5e75p-4},
	{0x1.3a14ed92812ffp-2, 0x1.9c11e67ed9d34p-7, 0x1.68aee76606f74p-1,
	 0x1.61701240aa576p-7, -0x1.0c435dad54428p-4, 0x1.fb20b46c9c8e5p-6},
	{0x1.578c194ca3564p-4, 0x1.83178e8eb1433p-5, 0x1.af1bf5bfb3aedp-2,
	 0x1.cf6982e24f3c3p-3, 0x1.be7270420aa78p-3, 0x1.d80c44903043bp-9},
	{-0x1.603ed33ed6397p-3, -0x1.056b6e7b40778p-7, 0x1.3c7d045225cdfp-2,
	 0x1.c2d492a61c70fp-2, 0x1.fe1a96da1fccfp-2, -0x1.1485a2fc73a04p-4}};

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
