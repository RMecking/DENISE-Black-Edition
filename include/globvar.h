/*------------------------------------------------------------------------
 *   globvar.h - global variables of DENISE Black-Edition  
 *   last update D. Koehn, 19.11.2017 
 *
 *  ----------------------------------------------------------------------*/

/* definition of global variables used in the finite difference programs*/
/* generally, for the names of the global variables
   uppercase letters are used */

float XS, YS, DH, TIME, DT, TS, DAMPING;
float TSNAP1, TSNAP2, TSNAPINC, *FL, TAU, ALPHA_VISC;
int Q_PARAMETERIZATION_MODE;
float Q_APPROX_FMIN, Q_APPROX_FMAX, Q_APPROX_DF;
/* SH-OPT-SCALE-01 optional records 123-127 (defaults = d4693e1 behaviour) */
int OPT_STEP_SCALING = 0, OPT_DIAG_OUT = 0;
float OPT_WEIGHT_PRIMARY = 1.0f, OPT_WEIGHT_RHO = 1.0f, OPT_WEIGHT_Q = 1.0f;
/* SH-PRECOND-01 optional records 128-131 (defaults = 8ca5738 behaviour) */
int OPT_PRECOND = 0, OPT_ALPHA_ADAPT = 0;
float OPT_PRECOND_EPS = 0.005f, OPT_ALPHA_ADAPT_FACTOR = 2.0f;
/* SH-LBFGS-01 optional records 132-133 (defaults = 86fd2bf behaviour) */
int OPT_LBFGS = 0, OPT_LBFGS_M = 5;
/* SH-S3: source signal support in seconds (< 0: 0.5*TIME); record 134 */
float STF_LENGTH = -1.0f;
/* K-5: exact SH history, 0 = full storage, > 0 segments, -1 automatic; record 135 */
int SH_EXACT_SEGMENTS = 0;
/* PSV-P-2b optional record 136 (default = previous behaviour) */
int OPT_BOUNDS = 0;
int OPT_LS_FAIL_NEXT_STAGE = 0;   /* PSV-P-2c record 137 */
/* SH-PRECOND-TOPO-01 optional records 138-145 (0 = off, previous behaviour) */
int OPT_PRECOND_REC_TERM = 0, SWS_TAPER_GRAD_RECEIVERS = 0, SWS_TAPER_GRAD_TOPO = 0;
float RECTAPER_RADIUS = 0.0f, RECTAPER_FLOOR = 0.0f, TOPOTAPER_LENGTH = 0.0f;
float TOPOTAPER_EXP = 0.0f, TOPOTAPER_CLIP = 0.0f;
/* PSV-OPT-WERKZEUGE-01 record 199: parabolic line search of the exact
 * visco-PSV FWI (W3), 0 = off (previous behaviour) */
int OPT_LS_PARABOLA = 0;
/* SH-TOPO-FS-01 records 200-201: staircase free surface of the exact
 * visco-SH path from a soil mask, 0 = off (previous behaviour) */
int SH_TOPO_FS = 0;
char SH_TOPO_FS_FILE[STRING_SIZE2] = "";
/* P6-C1-VORWAERTS-01 records 202-206: elastic P/SV forward run on a
 * terrain-following SBP grid, 0 = off (previous behaviour) */
int PSV_TOPO_C1 = 0;
int PSV_TOPO_DEPTH = 0;           /* record 207, P6-C1-OBERFLAECHE-01: y column = depth below the surface */
char PSV_TOPO_FILE[STRING_SIZE2] = "";
float PSV_TOPO_STRIP = 0.0f, PSV_TOPO_SPONGE_W = 0.0f, PSV_TOPO_SPONGE_RATE = 0.0f;
/* SH-FENSTER-01 record 208: table of time windows of the exact visco-SH FWI,
 * empty = off (previous behaviour) */
char SH_WINDOWS_FILE[STRING_SIZE2] = "";
/* SH-QUELLSIGNAL-01 records 209-210: source estimation of INV_STF 3 in the
 * exact visco-SH FWI, 0 = off (previous behaviour) */
int STF_TRACE_NORM = 0;           /* 1: every trace counts the same */
float STF_OFFSET_MIN = 0.0f;      /* m: traces with a smaller offset are left out */
/* A-1 records 150-153: M9 MODE=2 image conditioning, 0 = off */
int RTM_ILLUM = 0, RTM_IMAGE_IMPEDANCE = 0, RTM_IMAGE_LAPLACE = 0;
float RTM_ILLUM_EPS = 0.0f;
/* A-2 records 154-159: M9 MODE=2 LSRTM and reflection data, 0 = off */
int LSRTM_ITER = 0, RTM_DATA_RESIDUAL = 0, LSRTM_PRECOND = 0;
float LSRTM_RECTAPER_RADIUS = 0.0f, LSRTM_RECTAPER_FLOOR = 0.0f, LSRTM_PRECOND_EPS = 0.0f;
/* A-2 records 160-163: top mute of the imaging data, 0 = off */
int RTM_TOPMUTE = 0;
float RTM_TOPMUTE_THRESHOLD = 0.0f, RTM_TOPMUTE_SHIFT = 0.0f, RTM_TOPMUTE_TAPER = 0.0f;
/* A-3 records 164-168: RFWI on the M9 Born operator, 0 = off */
int RFWI_ITER = 0, RFWI_PARAM = 0, RFWI_CGLS = 0;
float RFWI_SMOOTH = 0.0f, RFWI_STEP = 0.0f;
/* PSV-P-3 record 170: forward modelling (MODE=0) with FREE_SURF=1 uses the
 * exact-path free surface (1) or the historical routines (0, default). */
int FREE_SURF_EXACT = 0;
/* PSV-P-3b records 171-174: fixed amplitude weight of the exact visco-PSV
 * objective (0 off, 1 trace norm of the observed data, 2 offset power). */
int DATA_WEIGHT = 0;
float DATA_WEIGHT_EPS = 0.01f, DATA_WEIGHT_POWER = 0.0f, DATA_WEIGHT_REF = 0.0f;
/* SH-S4 records 176-177: normalized cross-correlation (workflow LNORM 5) of
 * the exact visco-SH FWI per trace (0) or per shot (1), relative floor
 * (0 = built-in 1e-3).  Record 175 is not used. */
int NKK_SCOPE = 0;
float NKK_FLOOR = 0.0f;
/* SH-S4b records 178-179, zero selects the stage window / default floor. */
float AGC_HALF_WINDOW = 0.0f, AGC_FLOOR_REL = 0.0f;
/* PSV-P-5 record 184: flat fluid/solid contact, fluid <=> vs == 0 (0 off,
 * default; 1 on).  Records 180-183 are not read by read_par.c. */
int FLUID_CONTACT = 0;
/* B4-W records 187-195: data window, control shots and QC gathers of the
 * M9 MODE=2 RTM/LSRTM (docs/abb_b4w_window.md), 0 = off. */
int RTM_WINDOW = 0, LSRTM_CONTROL_STRIDE = 0, RTM_QC_STRIDE = 0;
float RTM_OFFSET_MIN = 0.0f, RTM_OFFSET_MAX = 0.0f, RTM_OFFSET_TAPER = 0.0f;
float RTM_SHIFT_SLOPE = 0.0f, RTM_SHIFT_KNEE = 0.0f, RTM_SHIFT_MAX = 0.0f;
float ANGLE;
float REFREC[4] = {0.0, 0.0, 0.0, 0.0}, FPML;
int SEISMO, NDT, NSRC = 1, SEIS_FORMAT, FREE_SURF, READMOD, READREC, SRCREC, FW = 0;
int NX, NY, NT, QUELLART, QUELLTYP, SNAP, SNAP_FORMAT, LOG, RUN_MULTIPLE_SHOTS, NTRG;
int L, BOUNDARY, DC, NXG, NYG, IDX, IDY, FDORDER, MAXRELERROR, SNAP_SHOT;
char SNAP_FILE[STRING_SIZE], SOURCE_FILE[STRING_SIZE], SIGNAL_FILE[STRING_SIZE];
char MFILE[STRING_SIZE], REC_FILE[STRING_SIZE];
char MIGRATION_SOURCE_PREFIX[STRING_SIZE2], MIGRATION_DATA_PREFIX[STRING_SIZE2];
char MIGRATION_IMAGE_PREFIX[STRING_SIZE2];
char SEIS_FILE_VX[STRING_SIZE], SEIS_FILE_VY[STRING_SIZE], LOG_FILE[STRING_SIZE];
char SEIS_FILE_CURL[STRING_SIZE], SEIS_FILE_DIV[STRING_SIZE], SEIS_FILE_P[STRING_SIZE];
char *FILEINP1;
FILE *FP;

/* Mpi-variables */
int NP, NPSP, NPROC, NPROCX, NPROCY, MYID, IENDX, IENDY;
int POS[3], INDEX[5];
int COLOR, NCOLORS, NSHOT1, NSHOT2, MYID_SHOT;
int NSHOTS; // read only in FD_PSV so far
const int TAG1 = 1, TAG2 = 2, TAG3 = 3, TAG4 = 4, TAG5 = 5, TAG6 = 6;
MPI_Comm DOMAIN_COMM, SHOT_COMM;

/* spatial adaptive Code variables*/
int check_id, cfgt_id, cfgt, jumpid;
float DH1;

/* TDFWI Code DENISE_elastic*/
int PHYSICS, MODE, INV_MOD_OUT, ADJ_SIGN;
char JACOBIAN[STRING_SIZE], DATA_DIR[STRING_SIZE];
int TAPER, TAPERLENGTH;
int GRADT1, GRADT2, GRADT3, GRADT4;
int ITERMAX, REC1, REC2, INVMAT1, QUELLTYPB;
int HESSIAN, GRAD_METHOD, NLBFGS, PCG_BETA;
float FC_HESS_START, FC_HESS_INC;
int MODEL_FILTER, FILT_SIZE;
float EPSILON, MUN, EPSILON_u, EPSILON_rho, EPSILON_ts;

int TESTSHOT_START, TESTSHOT_END, TESTSHOT_INCR;
int SWS_TAPER_GRAD_VERT, SWS_TAPER_GRAD_HOR, SWS_TAPER_GRAD_SOURCES, SWS_TAPER_CIRCULAR_PER_SHOT, SRTSHAPE, FILTSIZE;
int SWS_TAPER_FILE;
float SRTRADIUS, EXP_TAPER_GRAD_HOR;

int SPATFILTER, SPAT_FILT_SIZE, SPAT_FILT_1, SPAT_FILT_ITER;
int INV_RHO_ITER, INV_VS_ITER, INV_VP_ITER, INV_QS_ITER;
int MIN_ITER, GRAD_FORM, IDXI, IDYI, NTDTINV, NXNYI;

char INV_MODELFILE[STRING_SIZE], TFILE[STRING_SIZE];

float VPUPPERLIM, VPLOWERLIM, VSUPPERLIM, VSLOWERLIM, RHOUPPERLIM, RHOLOWERLIM;
float QSUPPERLIM, QSLOWERLIM;

float npower, k_max_PML;

int INV_STF, N_STF, N_STF_START;
float EPS_STF, OFFSETC_STF;
char PARA[STRING_SIZE];

int TIME_FILT, ORDER, SHOTINC;
float FC_START, FC_END, FC_INCR;

int LNORM, DTINV;

int STEPMAX;
float EPS_SCALE, SCALEFAC;

float PRO;

/* trace kill variables */
int TRKILL;
char TRKILL_FILE[STRING_SIZE];

int TIMEWIN, NORMALIZE;
float TWLENGTH_PLUS, TWLENGTH_MINUS, GAMMA;
char PICKS_FILE[STRING_SIZE];
char MISFIT_LOG_FILE[STRING_SIZE];

int GRAD_FILTER, FILT_SIZE_GRAD;

/* parameter for double difference time-lapse mode */
int TIMELAPSE;
char DATA_DIR_T0[STRING_SIZE];

/* parameters for energy weighted preconditioning */
int EPRECOND;

/* parameters for FD Hessian calculation */
int NFREQ;
float FC_HESS_START, FC_HESS_INC, FC;

/* parameters for wavenumber domain  damping */
float WD_DAMP, WD_DAMP1;

/* Reverse time modelling parameter */
int RTMOD;

/* parameters for offset muting */
float OFFSETC;
int OFFSET_MUTE;

/* scale density and Qs update */
float SCALERHO, SCALEQS;

/* corner frequencies for spike wavelet */
float FC_SPIKE_1, FC_SPIKE_2;
int ORDER_SPIKE;

/* parameter for gravity modelling/inversion */
int GRAVITY, NZGRAV, NGRAVB, GRAV_TYPE, BACK_DENSITY;
char GRAV_DATA_OUT[STRING_SIZE], GRAV_DATA_IN[STRING_SIZE], GRAV_STAT_POS[STRING_SIZE], DFILE[STRING_SIZE];
float LAM_GRAV, GAMMA_GRAV, LAM_GRAV_GRAD, L2_GRAV_IT1;

/* parameters for envelope calculation */
int ENV;

/* parameters for towed streamer */
int N_STREAMER;
float REC_INCR_X, REC_INCR_Y;

/* global average model parameters */
float C_vp, C_vs, C_rho, C_taus;
float C_vs_min, C_rho_min, C_taus_min;

/* Component weighting for QUELLTYPB = 5, 6, 7 */
float COMP_WEIGHT;

/* RTM parameter */
int RTM_SHOT;

/* parameters for output control */
int WRITE_STF, WRITEMOD;

/* parameters for time integation */
int N_ORDER;

/* parameters for ROWI */
int ROWI;
