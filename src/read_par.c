/**/
/*------------------------------------------------------------------------
 *   Read FD-Parameters from Stdin                           
 *   last update 05/04/2002
 *
 *  T. Bohlen
 *  ----------------------------------------------------------------------*/

/* reading input-parameter from input-file or stdin for
viscoelastic finite-differnce modelling with fdveps */

#include "fd.h"
#include <ctype.h>

/* A-3 records 164-168: check one scan of "%s =<number>".  The values are
 * read exactly as before; only a present record without a number is
 * rejected.  The record counts as absent (nothing was assigned, the
 * default 0 stays) in two cases: EOF, i.e. only white space follows the
 * last line (the read loop counts the final newline as a record), and one
 * assignment with a token that starts with '#' or '=', i.e. a comment
 * line or a line without a name that the loop counted as a record (a
 * blank line or indentation before it).
 * With two assignments the value is taken as read, as for every other
 * record, also when the token starts with '#' or '='. */
static void a3_record_check(int nread, const char *token, const char *record){
   char msg[STRING_SIZE];
   if ((nread==2) || (nread==EOF) || ((nread==1) && ((token[0]=='#') || (token[0]=='=')))) return;
   sprintf(msg," A-3 record %s is not a number (check the value). ",record);
   err(msg);
}

/* SH-QUELLSIGNAL-01: nothing but blanks may follow the value of a record, so
 * that 0.5 for an integer or 25,5 for 25.5 is not cut to a valid number.  The
 * newline stays for the line count. */
static void end_of_record(FILE *fp_in, const char *message){
   char extra[2];
   if(fscanf(fp_in,"%*[ \t\r]")==EOF) return;
   if(fscanf(fp_in,"%1[^\n]",extra)==1) err((char *)message);
}

void read_par(FILE *fp_in){

/* declaration of extern variables */
extern int   NX, NY, FDORDER, MAXRELERROR, QUELLART, SNAP, SNAP_FORMAT, SNAP_SHOT, L;
extern float DH, TIME, DT, TS, *FL, TAU, DAMPING;
extern float FPML;
extern int SEISMO, NDT, SEIS_FORMAT, FREE_SURF, READMOD, READREC, SRCREC, RUN_MULTIPLE_SHOTS;
extern int BOUNDARY, LOG, TAPER, TAPERLENGTH, FW, PHYSICS, MODE;
extern float TSNAP1, TSNAP2, TSNAPINC, REFREC[4];
extern char  MFILE[STRING_SIZE], SIGNAL_FILE[STRING_SIZE], LOG_FILE[STRING_SIZE], TFILE[STRING_SIZE];
extern char SNAP_FILE[STRING_SIZE], SOURCE_FILE[STRING_SIZE], REC_FILE[STRING_SIZE];
extern char MIGRATION_SOURCE_PREFIX[STRING_SIZE2], MIGRATION_DATA_PREFIX[STRING_SIZE2];
extern char MIGRATION_IMAGE_PREFIX[STRING_SIZE2];
extern char SEIS_FILE_VX[STRING_SIZE], SEIS_FILE_VY[STRING_SIZE];
extern char SEIS_FILE_CURL[STRING_SIZE], SEIS_FILE_DIV[STRING_SIZE], SEIS_FILE_P[STRING_SIZE];
extern char JACOBIAN[STRING_SIZE],DATA_DIR[STRING_SIZE];
extern int  NPROC, NPROCX, NPROCY, MYID, IDX, IDY; 
extern int GRADT1, GRADT2, GRADT3, GRADT4, ITERMAX, INVMAT1, GRAD_FORM, QUELLTYPB;
extern int HESSIAN, GRAD_METHOD, NFREQ, PCG_BETA, RTM_SHOT;
extern float FC_HESS_START, FC_HESS_INC;
extern int FILT_SIZE, MODEL_FILTER;
extern int FILT_SIZE_GRAD, GRAD_FILTER;

extern int TESTSHOT_START, TESTSHOT_END, TESTSHOT_INCR; 
extern int SWS_TAPER_GRAD_VERT, SWS_TAPER_GRAD_HOR, SWS_TAPER_GRAD_SOURCES, SWS_TAPER_CIRCULAR_PER_SHOT, SRTSHAPE, FILTSIZE;
extern int SWS_TAPER_FILE;
extern float SRTRADIUS, EXP_TAPER_GRAD_HOR;
extern int SPATFILTER, SPAT_FILT_SIZE, SPAT_FILT_1, SPAT_FILT_ITER;
extern int INV_RHO_ITER, INV_VP_ITER, INV_VS_ITER;
extern int MIN_ITER, RTMOD, INV_MOD_OUT;
extern char INV_MODELFILE[STRING_SIZE];
extern float VPUPPERLIM, VPLOWERLIM, VSUPPERLIM, VSLOWERLIM, RHOUPPERLIM, RHOLOWERLIM;
extern float QSUPPERLIM, QSLOWERLIM;
extern float npower, k_max_PML;

extern int INV_STF, N_STF, N_STF_START;
extern char PARA[STRING_SIZE];

extern int TIME_FILT, ORDER;
extern float FC_START, FC_END, FC_INCR;

extern int LNORM, DTINV;

extern int STEPMAX;
extern float EPS_SCALE, SCALEFAC;

extern float PRO; 

extern int TRKILL;
extern char TRKILL_FILE[STRING_SIZE];

extern int TIMEWIN, NORMALIZE;
extern float TWLENGTH_PLUS, TWLENGTH_MINUS, GAMMA;
extern char PICKS_FILE[STRING_SIZE];

extern char MISFIT_LOG_FILE[STRING_SIZE]; 

extern int TIMELAPSE;
extern char DATA_DIR_T0[STRING_SIZE];

extern float WD_DAMP;

extern float FC_SPIKE_1, FC_SPIKE_2;
extern int ORDER_SPIKE;

extern int N_STREAMER;
extern float REC_INCR_X, REC_INCR_Y;

extern int NLBFGS;

extern int GRAVITY, NGRAVB, NZGRAV, GRAV_TYPE;
extern char DFILE[STRING_SIZE];
extern int BACK_DENSITY;

extern int WRITE_STF, WRITEMOD;
extern int Q_PARAMETERIZATION_MODE;
extern float Q_APPROX_FMIN, Q_APPROX_FMAX, Q_APPROX_DF;
extern int OPT_STEP_SCALING, OPT_DIAG_OUT;
extern float OPT_WEIGHT_PRIMARY, OPT_WEIGHT_RHO, OPT_WEIGHT_Q;
extern int OPT_PRECOND, OPT_ALPHA_ADAPT;
extern float OPT_PRECOND_EPS, OPT_ALPHA_ADAPT_FACTOR;
extern int OPT_LBFGS, OPT_LBFGS_M;
extern float STF_LENGTH;
extern int SH_EXACT_SEGMENTS;
extern int OPT_BOUNDS;
extern int OPT_LS_FAIL_NEXT_STAGE;
extern int OPT_PRECOND_REC_TERM, SWS_TAPER_GRAD_RECEIVERS, SWS_TAPER_GRAD_TOPO;
extern float RECTAPER_RADIUS, RECTAPER_FLOOR, TOPOTAPER_LENGTH;
extern float TOPOTAPER_EXP, TOPOTAPER_CLIP;
extern int OPT_LS_PARABOLA;
extern int SH_TOPO_FS;
extern char SH_TOPO_FS_FILE[STRING_SIZE2];
extern char SH_WINDOWS_FILE[STRING_SIZE2];
extern int STF_TRACE_NORM;
extern float STF_OFFSET_MIN;
extern int PSV_TOPO_C1, PSV_TOPO_DEPTH;
extern char PSV_TOPO_FILE[STRING_SIZE2];
extern float PSV_TOPO_STRIP, PSV_TOPO_SPONGE_W, PSV_TOPO_SPONGE_RATE;
extern int RTM_ILLUM, RTM_IMAGE_IMPEDANCE, RTM_IMAGE_LAPLACE;
extern float RTM_ILLUM_EPS;
extern int LSRTM_ITER, RTM_DATA_RESIDUAL, LSRTM_PRECOND;
extern float LSRTM_RECTAPER_RADIUS, LSRTM_RECTAPER_FLOOR, LSRTM_PRECOND_EPS;
extern int RTM_TOPMUTE;
extern float RTM_TOPMUTE_THRESHOLD, RTM_TOPMUTE_SHIFT, RTM_TOPMUTE_TAPER;
extern int RFWI_ITER, RFWI_PARAM, RFWI_CGLS;
extern float RFWI_SMOOTH, RFWI_STEP;
extern int FREE_SURF_EXACT;
extern int DATA_WEIGHT;
extern float DATA_WEIGHT_EPS, DATA_WEIGHT_POWER, DATA_WEIGHT_REF;
extern int NKK_SCOPE;
extern float NKK_FLOOR, AGC_HALF_WINDOW, AGC_FLOOR_REL;
extern int FLUID_CONTACT;
extern int RTM_WINDOW, LSRTM_CONTROL_STRIDE, RTM_QC_STRIDE;
extern float RTM_OFFSET_MIN, RTM_OFFSET_MAX, RTM_OFFSET_TAPER;
extern float RTM_SHIFT_SLOPE, RTM_SHIFT_KNEE, RTM_SHIFT_MAX;

/* definition of local variables */
char s[120];
int  c=0, lineno=0, l, nread, next;

   while ((c=getc(fp_in)) != EOF){
      /* PSV-P-3b: after record 170, white space after a newline is skipped;
       * if only white space follows, the file ends and no record 171-179
       * starts (absent records keep their defaults).  Otherwise the first
       * visible character is pushed back (one character of ungetc is
       * guaranteed) and read by the comment check below.  The check
       * consumes the first character of every line, so without this a
       * final newline would count as a record.  No stream positioning is
       * used (text streams).  Lines before record 170 are read as before. */
      if ((c=='\n') && (lineno>=170)){
         do next=getc(fp_in); while ((next!=EOF) && isspace(next));
         if (next==EOF) break;
         ungetc(next,fp_in);
      }
      if ((c=='\n') && (getc(fp_in)!='#')){     
	 lineno++;
	 /* printf(" reading line %d \n",lineno);*/
	 switch (lineno){
         case 1 :
	    fscanf(fp_in,"%s =%i",s,&MODE);
	    break;
         case 2 :
	    fscanf(fp_in,"%s =%i",s,&PHYSICS);
	    break;
	 case 3 :
	    fscanf(fp_in,"%s =%i",s,&NPROCX);
	    break;
	 case 4 :
	    fscanf(fp_in,"%s =%i",s,&NPROCY);
	    break;     		
	 case 5 :
	    fscanf(fp_in,"%s =%i",s,&FDORDER);
	    break;
	 case 6 :
	    fscanf(fp_in,"%s =%i",s,&MAXRELERROR);
	    break;
	 case 7 :
	    fscanf(fp_in,"%s =%i",s,&NX);
	    break;
	 case 8 :
	    fscanf(fp_in,"%s =%i",s,&NY);
	    break;
	 case 9 :
	    fscanf(fp_in,"%s =%f",s,&DH);
	    break;
	 case 10 :
	    fscanf(fp_in,"%s =%f",s,&TIME);
	    break;
	 case 11 :
	    fscanf(fp_in,"%s =%f",s,&DT);
	    break;
	 case 12 :
	    fscanf(fp_in,"%s =%i",s,&QUELLART);
	    break;
	 case 13 :
	    fscanf(fp_in,"%s =%s",s,SIGNAL_FILE);
	    break;
	 case 14 :
	    fscanf(fp_in,"%s =%f",s,&TS);
	    break;
	 case 15 :
	    fscanf(fp_in,"%s =%i",s,&SRCREC);
	    break;
	 case 16 :
	    fscanf(fp_in,"%s =%s",s,SOURCE_FILE);
	    break;
	 case 17 :
            fscanf(fp_in,"\n%s =%i",s,&RUN_MULTIPLE_SHOTS);
            break;
	 case 18 :
            fscanf(fp_in,"%s =%f",s,&FC_SPIKE_1);
            break;
         case 19 :
            fscanf(fp_in,"%s =%f",s,&FC_SPIKE_2);
            break;   
	 case 20 :
            fscanf(fp_in,"%s =%i",s,&ORDER_SPIKE);
            break;
	 case 21 :
            fscanf(fp_in,"%s =%i",s,&WRITE_STF);
            break;
	 case 22 :
	    fscanf(fp_in,"%s =%i",s,&READMOD);
	    break;
	 case 23 :
	    fscanf(fp_in,"%s =%s",s,MFILE);
	    break;
	 case 24 :
            fscanf(fp_in,"%s =%i",s,&WRITEMOD);
            break;
	 case 25 :
	    fscanf(fp_in,"%s =%i",s,&L);
	    if (L < 0)
		err("Relaxation mechanism count L must be non-negative.");
	    FL=NULL;
	    if (L > 0) FL=vector(1,L);
	    break;
	 case 26 :
	    if (L > 0) {
		if (fscanf(fp_in,"%s =%f",s,&FL[1]) != 2)
		    err("Error while reading relaxation frequencies FL (record 26).");
		for (l=2;l<=L;l++) {
		    if (fscanf(fp_in,"%f",&FL[l]) != 1)
			err("Error while reading relaxation frequencies FL (record 26).");
		}
	    } else {
		float unused_frequency;

		if (fscanf(fp_in,"%s =%f",s,&unused_frequency) != 2)
		    err("Error while reading elastic FL placeholder (record 26).");
	    }
	    break;
	 case 27 :
	    fscanf(fp_in,"%s =%f",s,&TAU);
	    break;
	 case 28 :
	    fscanf(fp_in,"%s =%i",s,&FREE_SURF);
	    break;
	 case 29 :
	    fscanf(fp_in,"%s =%i",s,&FW);
	    if (FW<0) FW=0;
	    break;
	 case 30 :
	    fscanf(fp_in,"%s =%f",s,&DAMPING);
	    break;
	 case 31 :
            fscanf(fp_in,"%s =%f",s,&FPML);
            break;
	 case 32 :
            fscanf(fp_in,"%s =%f",s,&npower);
            break;
	 case 33 :
            fscanf(fp_in,"%s =%f",s,&k_max_PML);
            break;     			
	 case 34 :
	    fscanf(fp_in,"%s =%i",s,&BOUNDARY);
	    break;			
	 case 35 :
	    fscanf(fp_in,"%s =%i",s,&SNAP);
	    break;
	 case 36 :
	    fscanf(fp_in,"%s =%i",s,&SNAP_SHOT);
	    break;
	 case 37 :
	    fscanf(fp_in,"%s =%f",s,&TSNAP1);
	    break;
	 case 38 :
	    fscanf(fp_in,"%s =%f",s,&TSNAP2);
	    break;
	 case 39 :
	    fscanf(fp_in,"%s =%f",s,&TSNAPINC);
	    break;
	 case 40 :
	    fscanf(fp_in,"%s =%i",s,&IDX);
	    break;
	 case 41 :
	    fscanf(fp_in,"%s =%i",s,&IDY);
	    break;
	 case 42 :
	    fscanf(fp_in,"%s =%i",s,&SNAP_FORMAT);
	    break;
	 case 43 :
	    fscanf(fp_in,"%s =%s",s,SNAP_FILE);
	    break;
	 case 44 :
	    fscanf(fp_in,"%s =%i",s,&SEISMO);
	    break;
	 case 45 :
	    fscanf(fp_in,"%s =%i",s,&READREC);
	    break;
	 case 46 :
	    fscanf(fp_in,"%s =%s",s,REC_FILE);
	    break;
	 case 47 :
	    fscanf(fp_in,"%s =%f ,%f",s,&REFREC[1],&REFREC[2]);
	    break;
	 case 48 :
	    fscanf(fp_in,"%s =%i",s,&N_STREAMER);
	    break;
	 case 49 :
	    fscanf(fp_in,"%s =%f",s,&REC_INCR_X);
	    break;
	 case 50 :
	    fscanf(fp_in,"%s =%f",s,&REC_INCR_Y);
	    break;
	 case 51 :
	    fscanf(fp_in,"%s =%i",s,&NDT);
	    break;
	 case 52 :
	    fscanf(fp_in,"%s =%i",s,&SEIS_FORMAT);
	    break;
	 case 53 :
	    fscanf(fp_in,"%s =%s",s,SEIS_FILE_VX);
	    break;
	 case 54 :
	    fscanf(fp_in,"%s =%s",s,SEIS_FILE_VY);
	    break;
	 case 55 :
	    fscanf(fp_in,"%s =%s",s,SEIS_FILE_CURL);
	    break;
	 case 56 :
	    fscanf(fp_in,"%s =%s",s,SEIS_FILE_DIV);
	    break;
	 case 57 :
	    fscanf(fp_in,"%s =%s",s,SEIS_FILE_P);
	    break;     			
	 case 58 :
	    fscanf(fp_in,"%s =%s",s,LOG_FILE);
	    break;     			
	 case 59 :
	    fscanf(fp_in,"%s =%i",s,&LOG);
	    break; 
	 case 60 :
	    fscanf(fp_in,"%s =%i",s,&ITERMAX);
	    break;    
	 case 61 :
	    fscanf(fp_in,"%s =%s",s,JACOBIAN);
	    break;   
	 case 62 :
	    fscanf(fp_in,"%s =%s",s,DATA_DIR);
	    break;    
	 case 63 :
	    fscanf(fp_in,"%s =%i",s,&TAPER);
	    break;
	 case 64 :
	    fscanf(fp_in,"%s =%i",s,&TAPERLENGTH);
	    break;        	
	 case 65 :
	    fscanf(fp_in,"%s =%i, %i, %i, %i",s,&GRADT1,&GRADT2,&GRADT3,&GRADT4);
	    break; 
	 case 66 :
	    fscanf(fp_in,"%s =%i",s,&INVMAT1);
	    break;
	 case 67 :
	    fscanf(fp_in,"%s =%i",s,&GRAD_FORM);
	    break;
         case 68 :
            fscanf(fp_in,"%s =%i",s,&QUELLTYPB);
            break; 
	 case 69 :
	    fscanf(fp_in,"%s =%i, %i, %i",s,&TESTSHOT_START,&TESTSHOT_END,&TESTSHOT_INCR); 
	    break; 
	 case 70 :
            fscanf(fp_in,"%s =%i",s,&SWS_TAPER_GRAD_VERT);
            break;            	        
	 case 71 :
            fscanf(fp_in,"%s =%i",s,&SWS_TAPER_GRAD_HOR);
            break; 
         case 72 :
            fscanf(fp_in,"%s =%f",s,&EXP_TAPER_GRAD_HOR);
            break;
	 case 73 :
            fscanf(fp_in,"%s =%i",s,&SWS_TAPER_GRAD_SOURCES);
            break; 
	 case 74 :
            fscanf(fp_in,"%s =%i",s,&SWS_TAPER_CIRCULAR_PER_SHOT);
            break;    
	 case 75 :
            fscanf(fp_in,"%s =%i",s,&SRTSHAPE);
            break;   
	 case 76 :
            fscanf(fp_in,"%s =%f",s,&SRTRADIUS);
            break; 
	 case 77 :
            fscanf(fp_in,"%s =%i",s,&FILTSIZE);
            break;
         case 78 :
            fscanf(fp_in,"%s =%i",s,&SWS_TAPER_FILE);
            break;
	 case 79 :
	    fscanf(fp_in,"%s =%s",s,TFILE);
	    break;
	 case 80 :
            fscanf(fp_in,"%s =%i",s,&INV_MOD_OUT);
            break;                          
	 case 81 :
            fscanf(fp_in,"%s =%s",s,INV_MODELFILE);
            break;
	 case 82 :
            fscanf(fp_in,"%s =%f",s,&VPUPPERLIM);
            break;
	 case 83 :
            fscanf(fp_in,"%s =%f",s,&VPLOWERLIM);
            break; 
	 case 84 :
            fscanf(fp_in,"%s =%f",s,&VSUPPERLIM);
            break; 
	 case 85 :
            fscanf(fp_in,"%s =%f",s,&VSLOWERLIM);
            break;
	 case 86 :
            fscanf(fp_in,"%s =%f",s,&RHOUPPERLIM);
            break;
	 case 87 :
            fscanf(fp_in,"%s =%f",s,&RHOLOWERLIM);
            break;
	 case 88 :
            fscanf(fp_in,"%s =%f",s,&QSUPPERLIM);
            break;
	 case 89 :
            fscanf(fp_in,"%s =%f",s,&QSLOWERLIM);
            break;
	 case 90 :         
            fscanf(fp_in,"%s =%i",s,&GRAD_METHOD);                         
            break;
	 case 91 :         
            fscanf(fp_in,"%s =%i",s,&PCG_BETA);                         
            break;
	 case 92 :         
            fscanf(fp_in,"%s =%i",s,&NLBFGS);                         
            break;   
	 case 93 :         
            fscanf(fp_in,"%s =%i",s,&MODEL_FILTER);                         
            break;  
	 case 94 :         
            fscanf(fp_in,"%s =%i",s,&FILT_SIZE);                         
            break;  
	 case 95 :
	   fscanf(fp_in,"%s =%i",s,&DTINV);                         
            break;
	 case 96 :
	   fscanf(fp_in,"%s =%f",s,&EPS_SCALE);                         
            break;
	 case 97 :
	   fscanf(fp_in,"%s =%i",s,&STEPMAX);                         
            break;
	 case 98 :
	   fscanf(fp_in,"%s =%f",s,&SCALEFAC);                         
            break;
	 case 99 :
	   fscanf(fp_in,"%s =%i",s,&TRKILL);                         
            break;
	 case 100 :
	   fscanf(fp_in,"%s =%s",s,TRKILL_FILE);                         
            break;
	 case 101 :
	   fscanf(fp_in,"%s =%s",s,PICKS_FILE);                         
            break;
	 case 102 :
	   fscanf(fp_in,"%s =%s",s,&MISFIT_LOG_FILE);                         
            break; 
	 case 103 :
	   fscanf(fp_in,"%s =%i",s,&MIN_ITER);                         
            break; 
	 case 104 :
	   fscanf(fp_in,"%s =%i",s,&GRAD_FILTER);                         
            break; 
	 case 105 :
	   fscanf(fp_in,"%s =%i",s,&FILT_SIZE_GRAD);                         
            break;
         case 106 : 
           fscanf(fp_in,"%s =%i",s,&TIMELAPSE);
            break;
         case 107 :                      
           fscanf(fp_in,"%s =%s",s,DATA_DIR_T0);
            break;       
         case 108 :
           fscanf(fp_in,"%s =%i",s,&RTMOD);
           break;
	 case 109 :
	   fscanf(fp_in,"%s =%i",s,&GRAVITY);
	    break;
	 case 110 :
	   fscanf(fp_in,"%s =%i",s,&NGRAVB);
	    break;
	 case 111 :
	   fscanf(fp_in,"%s =%i",s,&NZGRAV);
	    break;
	 case 112 :
	   fscanf(fp_in,"%s =%i",s,&GRAV_TYPE);
	    break;   
	 case 113 :
	   fscanf(fp_in,"%s =%i",s,&BACK_DENSITY);
	    break;
	 case 114 :
	   fscanf(fp_in,"%s =%s",s,DFILE);
	    break;
	 case 115 :
	   fscanf(fp_in,"%s =%i",s,&RTM_SHOT);
	    break;   
	 case 116 :
	   fscanf(fp_in,"%s =%i",s,&Q_PARAMETERIZATION_MODE);
	    break;
	 case 117 :
	   fscanf(fp_in,"%s =%f",s,&Q_APPROX_FMIN);
	    break;
	 case 118 :
	   fscanf(fp_in,"%s =%f",s,&Q_APPROX_FMAX);
	    break;
	 case 119 :
	   fscanf(fp_in,"%s =%f",s,&Q_APPROX_DF);
	    break;
	 case 120 :
	   fscanf(fp_in,"%s =%255s",s,MIGRATION_SOURCE_PREFIX);
	    break;
	 case 121 :
	   fscanf(fp_in,"%s =%255s",s,MIGRATION_DATA_PREFIX);
	    break;
	 case 122 :
	   fscanf(fp_in,"%s =%255s",s,MIGRATION_IMAGE_PREFIX);
	    break;
	 /* SH-OPT-SCALE-01: optional, read in order; absent records keep defaults */
	 case 123 :
	   fscanf(fp_in,"%s =%i",s,&OPT_STEP_SCALING);
	    break;
	 case 124 :
	   fscanf(fp_in,"%s =%f",s,&OPT_WEIGHT_PRIMARY);
	    break;
	 case 125 :
	   fscanf(fp_in,"%s =%f",s,&OPT_WEIGHT_RHO);
	    break;
	 case 126 :
	   fscanf(fp_in,"%s =%f",s,&OPT_WEIGHT_Q);
	    break;
	 case 127 :
	   fscanf(fp_in,"%s =%i",s,&OPT_DIAG_OUT);
	    break;
	 /* SH-PRECOND-01: optional, read in order; absent records keep defaults */
	 case 128 :
	   fscanf(fp_in,"%s =%i",s,&OPT_PRECOND);
	    break;
	 case 129 :
	   fscanf(fp_in,"%s =%f",s,&OPT_PRECOND_EPS);
	    break;
	 case 130 :
	   fscanf(fp_in,"%s =%i",s,&OPT_ALPHA_ADAPT);
	    break;
	 case 131 :
	   fscanf(fp_in,"%s =%f",s,&OPT_ALPHA_ADAPT_FACTOR);
	    break;
	 /* SH-LBFGS-01: optional, read in order; absent records keep defaults */
	 case 132 :
	   fscanf(fp_in,"%s =%i",s,&OPT_LBFGS);
	    break;
	 case 133 :
	   fscanf(fp_in,"%s =%i",s,&OPT_LBFGS_M);
	    break;
	 /* SH-S3: optional, read in order; absent record keeps the default */
	 case 134 :
	   fscanf(fp_in,"%s =%f",s,&STF_LENGTH);
	    break;
	 /* K-5: optional, read in order; absent record keeps the default 0 */
	 case 135 :
	   fscanf(fp_in,"%s =%i",s,&SH_EXACT_SEGMENTS);
	    break;
	 /* PSV-P-2b: optional, read in order; 0 if absent */
	 case 136 :
	   fscanf(fp_in,"%s =%i",s,&OPT_BOUNDS);
	    break;
	 /* PSV-P-2c: optional, read in order; 0 if absent */
	 case 137 :
	   fscanf(fp_in,"%s =%i",s,&OPT_LS_FAIL_NEXT_STAGE);
	    break;
	 /* SH-PRECOND-TOPO-01: optional, read in order; 0 if absent */
	 case 138 :
	   fscanf(fp_in,"%s =%i",s,&OPT_PRECOND_REC_TERM);
	    break;
	 case 139 :
	   fscanf(fp_in,"%s =%i",s,&SWS_TAPER_GRAD_RECEIVERS);
	    break;
	 case 140 :
	   fscanf(fp_in,"%s =%f",s,&RECTAPER_RADIUS);
	    break;
	 case 141 :
	   fscanf(fp_in,"%s =%f",s,&RECTAPER_FLOOR);
	    break;
	 case 142 :
	   fscanf(fp_in,"%s =%i",s,&SWS_TAPER_GRAD_TOPO);
	    break;
	 case 143 :
	   fscanf(fp_in,"%s =%f",s,&TOPOTAPER_LENGTH);
	    break;
	 case 144 :
	   fscanf(fp_in,"%s =%f",s,&TOPOTAPER_EXP);
	    break;
	 case 145 :
	   fscanf(fp_in,"%s =%f",s,&TOPOTAPER_CLIP);
	    break;
	 /* A-1: optional, read in order; 0 if absent. Records 138-145 are read
	  * above (SH-PRECOND-TOPO-01) and 146-149 are skipped (default branch),
	  * so a file needs lines up to 149 before these records apply. */
	 case 150 :
	   fscanf(fp_in,"%s =%i",s,&RTM_ILLUM);
	    break;
	 case 151 :
	   fscanf(fp_in,"%s =%f",s,&RTM_ILLUM_EPS);
	    break;
	 case 152 :
	   fscanf(fp_in,"%s =%i",s,&RTM_IMAGE_IMPEDANCE);
	    break;
	 case 153 :
	   fscanf(fp_in,"%s =%i",s,&RTM_IMAGE_LAPLACE);
	    break;
	 /* A-2: optional, read in order; 0 if absent */
	 case 154 :
	   fscanf(fp_in,"%s =%i",s,&LSRTM_ITER);
	    break;
	 case 155 :
	   fscanf(fp_in,"%s =%i",s,&RTM_DATA_RESIDUAL);
	    break;
	 case 156 :
	   fscanf(fp_in,"%s =%i",s,&LSRTM_PRECOND);
	    break;
	 case 157 :
	   fscanf(fp_in,"%s =%f",s,&LSRTM_RECTAPER_RADIUS);
	    break;
	 case 158 :
	   fscanf(fp_in,"%s =%f",s,&LSRTM_RECTAPER_FLOOR);
	    break;
	 case 159 :
	   fscanf(fp_in,"%s =%f",s,&LSRTM_PRECOND_EPS);
	    break;
	 /* A-2 top mute: optional, read in order; 0 if absent */
	 case 160 :
	   fscanf(fp_in,"%s =%i",s,&RTM_TOPMUTE);
	    break;
	 case 161 :
	   fscanf(fp_in,"%s =%f",s,&RTM_TOPMUTE_THRESHOLD);
	    break;
	 case 162 :
	   fscanf(fp_in,"%s =%f",s,&RTM_TOPMUTE_SHIFT);
	    break;
	 case 163 :
	   fscanf(fp_in,"%s =%f",s,&RTM_TOPMUTE_TAPER);
	    break;
	 /* A-3 RFWI: optional, read in order; 0 if absent (see a3_record_check). */
	 case 164 :
	   nread=fscanf(fp_in,"%s =%i",s,&RFWI_ITER);
	   a3_record_check(nread,s,"164 RFWI_ITER");
	    break;
	 case 165 :
	   nread=fscanf(fp_in,"%s =%f",s,&RFWI_SMOOTH);
	   a3_record_check(nread,s,"165 RFWI_SMOOTH");
	    break;
	 case 166 :
	   nread=fscanf(fp_in,"%s =%i",s,&RFWI_PARAM);
	   a3_record_check(nread,s,"166 RFWI_PARAM");
	    break;
	 case 167 :
	   nread=fscanf(fp_in,"%s =%f",s,&RFWI_STEP);
	   a3_record_check(nread,s,"167 RFWI_STEP");
	    break;
	 case 168 :
	   nread=fscanf(fp_in,"%s =%i",s,&RFWI_CGLS);
	   a3_record_check(nread,s,"168 RFWI_CGLS");
	    break;
	 /* PSV-P-3: optional, 0 if absent.  Records 146-149 and 169 are
	  * skipped here (default branch), so a file needs lines up to 169. */
	 case 170 :
	   fscanf(fp_in,"%s =%i",s,&FREE_SURF_EXACT);
	    break;
	 /* PSV-P-3b: optional amplitude weight of the exact visco-PSV
	  * objective; defaults DATA_WEIGHT=0, EPS=0.01, POWER=0, REF=0. */
	 case 171 :
	   if(fscanf(fp_in,"%s =%i",s,&DATA_WEIGHT)!=2)
	      err(" PSV-P-3b record 171 DATA_WEIGHT is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 case 172 :
	   if(fscanf(fp_in,"%s =%f",s,&DATA_WEIGHT_EPS)!=2)
	      err(" PSV-P-3b record 172 DATA_WEIGHT_EPS is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 case 173 :
	   if(fscanf(fp_in,"%s =%f",s,&DATA_WEIGHT_POWER)!=2)
	      err(" PSV-P-3b record 173 DATA_WEIGHT_POWER is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 case 174 :
	   if(fscanf(fp_in,"%s =%f",s,&DATA_WEIGHT_REF)!=2)
	      err(" PSV-P-3b record 174 DATA_WEIGHT_REF is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 /* SH-S4: optional, 0 if absent.  Record 175 is skipped here
	  * (default branch), so a file that sets 176/177 needs a line 175. */
	 case 176 :
	   if(fscanf(fp_in,"%s =%i",s,&NKK_SCOPE)!=2)
	      err(" SH-S4 record 176 NKK_SCOPE is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 case 177 :
	   if(fscanf(fp_in,"%s =%f",s,&NKK_FLOOR)!=2)
	      err(" SH-S4 record 177 NKK_FLOOR is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 case 178 :
           if(fscanf(fp_in,"%s =%f",s,&AGC_HALF_WINDOW)!=2)
              err(" SH-S4b record 178 AGC_HALF_WINDOW is not a number. ");
           break;
         case 179 :
           if(fscanf(fp_in,"%s =%f",s,&AGC_FLOOR_REL)!=2)
              err(" SH-S4b record 179 AGC_FLOOR_REL is not a number. ");
           break;
	 /* PSV-P-5: optional, 0 if absent.  Records 180-183 are skipped here
	  * (default branch), so a file that sets 184 needs lines 175-183. */
	 case 184 :
	   if(fscanf(fp_in,"%s =%i",s,&FLUID_CONTACT)!=2)
	      err(" PSV-P-5 record 184 FLUID_CONTACT is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 /* B4-W: optional, 0 if absent.  Records 185-186 are skipped here
	  * (default branch), so a file that sets 187-195 needs lines up to 186. */
	 case 187 :
	   if(fscanf(fp_in,"%s =%i",s,&RTM_WINDOW)!=2)
	      err(" B4-W record 187 RTM_WINDOW is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 case 188 :
	   if(fscanf(fp_in,"%s =%f",s,&RTM_OFFSET_MIN)!=2)
	      err(" B4-W record 188 RTM_OFFSET_MIN is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 case 189 :
	   if(fscanf(fp_in,"%s =%f",s,&RTM_OFFSET_MAX)!=2)
	      err(" B4-W record 189 RTM_OFFSET_MAX is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 case 190 :
	   if(fscanf(fp_in,"%s =%f",s,&RTM_OFFSET_TAPER)!=2)
	      err(" B4-W record 190 RTM_OFFSET_TAPER is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 case 191 :
	   if(fscanf(fp_in,"%s =%f",s,&RTM_SHIFT_SLOPE)!=2)
	      err(" B4-W record 191 RTM_SHIFT_SLOPE is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 case 192 :
	   if(fscanf(fp_in,"%s =%f",s,&RTM_SHIFT_KNEE)!=2)
	      err(" B4-W record 192 RTM_SHIFT_KNEE is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 case 193 :
	   if(fscanf(fp_in,"%s =%f",s,&RTM_SHIFT_MAX)!=2)
	      err(" B4-W record 193 RTM_SHIFT_MAX is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 case 194 :
	   if(fscanf(fp_in,"%s =%i",s,&LSRTM_CONTROL_STRIDE)!=2)
	      err(" B4-W record 194 LSRTM_CONTROL_STRIDE is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 case 195 :
	   if(fscanf(fp_in,"%s =%i",s,&RTM_QC_STRIDE)!=2)
	      err(" B4-W record 195 RTM_QC_STRIDE is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 /* PSV-OPT-WERKZEUGE-01: optional, 0 if absent.  Records 196-198 are
	  * skipped here (default branch), so a file that sets 199 needs lines
	  * up to 198. */
	 case 199 :
	   if(fscanf(fp_in,"%s =%i",s,&OPT_LS_PARABOLA)!=2)
	      err(" PSV-OPT-WERKZEUGE-01 record 199 OPT_LS_PARABOLA is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 /* SH-TOPO-FS-01: optional, 0 if absent. */
	 case 200 :
	   if(fscanf(fp_in,"%s =%i",s,&SH_TOPO_FS)!=2)
	      err(" SH-TOPO-FS-01 record 200 SH_TOPO_FS is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 case 201 :
	   if(fscanf(fp_in,"%s =%255s",s,SH_TOPO_FS_FILE)!=2)
	      err(" SH-TOPO-FS-01 record 201 SH_TOPO_FS_FILE is missing (check the line). ");
	    break;
	 /* P6-C1-VORWAERTS-01: optional, off if absent. */
	 case 202 :
	   if(fscanf(fp_in,"%s =%i",s,&PSV_TOPO_C1)!=2)
	      err(" P6-C1 record 202 PSV_TOPO_C1 is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 case 203 :
	   if(fscanf(fp_in,"%s =%255s",s,PSV_TOPO_FILE)!=2)
	      err(" P6-C1 record 203 PSV_TOPO_FILE is missing (check the line). ");
	    break;
	 case 204 :
	   if(fscanf(fp_in,"%s =%f",s,&PSV_TOPO_STRIP)!=2)
	      err(" P6-C1 record 204 PSV_TOPO_STRIP is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 case 205 :
	   if(fscanf(fp_in,"%s =%f",s,&PSV_TOPO_SPONGE_W)!=2)
	      err(" P6-C1 record 205 PSV_TOPO_SPONGE_W is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 case 206 :
	   if(fscanf(fp_in,"%s =%f",s,&PSV_TOPO_SPONGE_RATE)!=2)
	      err(" P6-C1 record 206 PSV_TOPO_SPONGE_RATE is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 /* P6-C1-OBERFLAECHE-01: optional, 0 if absent. */
	 case 207 :
	   if(fscanf(fp_in,"%s =%i",s,&PSV_TOPO_DEPTH)!=2)
	      err(" P6-C1 record 207 PSV_TOPO_DEPTH is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	    break;
	 /* SH-FENSTER-01: optional, off if absent, empty or "-".  The rest of
	  * the line is read, so that an empty value does not take the next
	  * line.  The final newline goes back for the line count. */
	 case 208 :
	    {
	      char value[STRING_SIZE2+2], extra[2];
	      if(fscanf(fp_in,"%*[^=\n]")==EOF || getc(fp_in)!='=')
	         err(" SH-FENSTER-01 record 208 SH_WINDOWS_FILE: the line has no '='. ");
	      value[0]='\0';
	      if(fscanf(fp_in,"%*[ \t]")==EOF) break;
	      if(fscanf(fp_in,"%257[^ \t\r\n]",value)==EOF) break;
	      if(strlen(value)>=STRING_SIZE2)
	         err(" SH-FENSTER-01 record 208 SH_WINDOWS_FILE: the file name is longer than 255 characters. ");
	      fscanf(fp_in,"%*[ \t\r]");
	      if(fscanf(fp_in,"%1[^\n]",extra)==1)
	         err(" SH-FENSTER-01 record 208 SH_WINDOWS_FILE: the line has more than one entry after '='. ");
	      if(strcmp(value,"-")!=0) strcpy(SH_WINDOWS_FILE,value);
	    }
	    break;
	 /* SH-QUELLSIGNAL-01: optional, 0 if absent. */
	 case 209 :
	   if(fscanf(fp_in,"%s =%i",s,&STF_TRACE_NORM)!=2)
	      err(" SH-QUELLSIGNAL-01 record 209 STF_TRACE_NORM is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	   end_of_record(fp_in," SH-QUELLSIGNAL-01 record 209 STF_TRACE_NORM must be 0 or 1 with nothing after it (no decimals, no comment). ");
	    break;
	 case 210 :
	   if(fscanf(fp_in,"%s =%f",s,&STF_OFFSET_MIN)!=2)
	      err(" SH-QUELLSIGNAL-01 record 210 STF_OFFSET_MIN is not a number (check the value; a line after record 170 must not be indented with a one-character name). ");
	   end_of_record(fp_in," SH-QUELLSIGNAL-01 record 210 STF_OFFSET_MIN must be one number with a decimal point and nothing after it (no decimal comma, no comment). ");
	    break;
	 default:
	    break;
	 }
	 }
      }

/* define total number of MPI processes*/
NPROC = NPROCX*NPROCY;

fclose(fp_in);

}
