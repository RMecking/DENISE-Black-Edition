/*------------------------------------------------------------------------
 *  Check if parameters MODE and PHYSICS are reasonable
 *
 *  D. Koehn
 *  Kiel, 02.02.2017
 *  ----------------------------------------------------------------------*/

#include "fd.h"

/* printing all important parameters on stdout */
void check_mode_phys(){

	/* declaration of extern variables */
        extern int MODE, PHYSICS, MYID, INVMAT1;
        extern int RTM_ILLUM, RTM_IMAGE_IMPEDANCE, RTM_IMAGE_LAPLACE;
        extern float RTM_ILLUM_EPS;
        extern int LSRTM_ITER, RTM_DATA_RESIDUAL, LSRTM_PRECOND;
        extern float LSRTM_RECTAPER_RADIUS, LSRTM_RECTAPER_FLOOR, LSRTM_PRECOND_EPS;
        extern int RTM_TOPMUTE;
        extern float RTM_TOPMUTE_THRESHOLD, RTM_TOPMUTE_SHIFT, RTM_TOPMUTE_TAPER;
        extern int RFWI_ITER, RFWI_PARAM, RFWI_CGLS;
        extern float RFWI_SMOOTH, RFWI_STEP;
        extern int FREE_SURF_EXACT, FREE_SURF, L, FDORDER, BOUNDARY, FW;
        extern int DATA_WEIGHT, NKK_SCOPE, FLUID_CONTACT, READMOD;
        extern float NKK_FLOOR, AGC_HALF_WINDOW, AGC_FLOOR_REL;
        extern int SH_TOPO_FS, NPROCX, NPROCY, NCOLORS;
        extern char SH_TOPO_FS_FILE[STRING_SIZE2];
        extern char SH_WINDOWS_FILE[STRING_SIZE2];
        extern int STF_TRACE_NORM;
        extern float STF_OFFSET_MIN;

        if (MYID==0){

		/* These paths compute every shot in every group, and their exchange
		 * between subdomains does not know groups: the run would hang. */
		if(NCOLORS>1 && (PHYSICS==2 || PHYSICS==3 || PHYSICS==4 || (PHYSICS==5 && L==0)))
			err(" Shot groups (more than NPROCX*NPROCY processes) are not available for PHYSICS=2, 3, 4 and for elastic SH (PHYSICS=5, L=0); start exactly NPROCX*NPROCY processes. ");

		/* SH-TOPO-FS-01 records 200-201 (docs/sh_topo_fs_01_contract.md);
		 * the mask itself is checked before the first time step. */
		if(SH_TOPO_FS!=0 && SH_TOPO_FS!=1)
			err(" SH-TOPO-FS-01 record 200 (SH_TOPO_FS) must be 0 or 1. ");
		if(SH_TOPO_FS==1 && !((PHYSICS==5)&&(MODE==0||MODE==1)&&(L>=1)&&(FREE_SURF==0)&&
		   (FDORDER==4||FDORDER==8)&&(BOUNDARY==0)&&(FW>0)&&(NPROCX==1)&&(NPROCY==1)))
			err(" SH-TOPO-FS-01 record 200 SH_TOPO_FS=1 requires PHYSICS=5, MODE=0 or 1, L>=1, FREE_SURF=0, FDORDER=4 or 8, BOUNDARY=0, CPML (FW>0) and NPROCX=NPROCY=1. ");
		if(SH_TOPO_FS==1 && SH_TOPO_FS_FILE[0]=='\0')
			err(" SH-TOPO-FS-01 record 201 (SH_TOPO_FS_FILE) is missing. ");

		/* P6-C1-VORWAERTS-01 records 202-207 (docs/p6_c1_vorwaerts_01_contract.md);
		 * the height profile is checked before the first time step. */
		psv_topo_c1_check_config();

		/* PSV-P-3 record 170 selects the exact free surface for MODE=0;
		 * the exact FWI (MODE=1) always uses it.  Only its envelope. */
		if(FREE_SURF_EXACT!=0 && FREE_SURF_EXACT!=1)
			err(" PSV-P-3 record 170 (FREE_SURF_EXACT) must be 0 or 1. ");
		if(FREE_SURF_EXACT==1 && !((PHYSICS==1)&&(MODE==0||MODE==1)&&(FREE_SURF==1)&&
		   (L==1)&&(FDORDER==4||FDORDER==8)&&(INVMAT1==1)&&(BOUNDARY==0)&&(FW>0)))
			err(" PSV-P-3 record 170 FREE_SURF_EXACT=1 requires PHYSICS=1, MODE=0 or 1, FREE_SURF=1, L=1, FDORDER=4 or 8, INVMAT1=1, BOUNDARY=0 and CPML (FW>0). ");

		/* PSV-P-5 record 184: flat fluid/solid contact on the CPU visco-PSV
		 * path; the CUDA backend is a follow-up and is refused here. */
		if(FLUID_CONTACT!=0 && FLUID_CONTACT!=1)
			err(" PSV-P-5 record 184 (FLUID_CONTACT) must be 0 or 1. ");
		if(FLUID_CONTACT==1 && !((PHYSICS==1)&&(MODE==0||MODE==1)&&(L==1)&&
		   (FDORDER==4||FDORDER==8)&&(INVMAT1==1)&&(READMOD==1)&&
		   (FREE_SURF==0||MODE==1||FREE_SURF_EXACT==1)))
			err(" PSV-P-5 record 184 FLUID_CONTACT=1 requires PHYSICS=1, MODE=0 or 1, L=1, FDORDER=4 or 8, INVMAT1=1, READMOD=1 and, with FREE_SURF=1 in MODE=0, FREE_SURF_EXACT=1. ");
		if(FLUID_CONTACT==1 && getenv("DENISE_PSV_BACKEND") &&
		   strcmp(getenv("DENISE_PSV_BACKEND"),"cuda")==0)
			err(" PSV-P-5 record 184 FLUID_CONTACT=1 is not available on the CUDA backend (DENISE_PSV_BACKEND=cuda); use the CPU backend. ");

		/* PSV-P-3b record 171 acts only in the exact visco-PSV FWI; the
		 * value ranges are checked per stage by the exact driver. */
		if(DATA_WEIGHT!=0 && !((PHYSICS==1)&&(MODE==1)&&(L==1)&&(FDORDER==4||FDORDER==8)&&(INVMAT1==1)))
			err(" PSV-P-3b record 171 DATA_WEIGHT must be 0 outside the exact visco-PSV FWI (PHYSICS=1, MODE=1, L=1, FDORDER=4 or 8, INVMAT1=1). ");

		/* SH-S4 records 176-177 act only in the exact visco-SH FWI; the
		 * value ranges are checked by the exact driver. */
		if((AGC_HALF_WINDOW!=0.0f || AGC_FLOOR_REL!=0.0f) && !(PHYSICS==5 && MODE==1 && L>0))
			err(" SH-S4b records 178-179 must be 0 outside the exact visco-SH FWI. ");
		if((NKK_SCOPE!=0 || NKK_FLOOR!=0.0f) && !((PHYSICS==5)&&(MODE==1)&&(L>0)))
			err(" SH-S4 records 176-177 (NKK_SCOPE, NKK_FLOOR) must be 0 outside the exact visco-SH FWI (PHYSICS=5, MODE=1, L>0). ");

		/* SH-FENSTER-01 record 208 acts only in the exact visco-SH FWI; the
		 * table is checked by the exact driver. */
		if(SH_WINDOWS_FILE[0]!='\0' && !((PHYSICS==5)&&(MODE==1)&&(L>0)))
			err(" SH-FENSTER-01 record 208 (SH_WINDOWS_FILE) must be absent, empty or '-' outside the exact visco-SH FWI (PHYSICS=5, MODE=1, L>0). ");

		/* SH-QUELLSIGNAL-01 records 209-210 likewise; the values are checked
		 * by the exact driver. */
		if((STF_TRACE_NORM!=0 || STF_OFFSET_MIN!=0.0f) && !((PHYSICS==5)&&(MODE==1)&&(L>0)))
			err(" SH-QUELLSIGNAL-01 records 209-210 (STF_TRACE_NORM, STF_OFFSET_MIN) must be 0 outside the exact visco-SH FWI (PHYSICS=5, MODE=1, L>0). ");

		/* A-1 records 150-153 exist only on the M9 elastic P/SV MODE=2 path. */
		if(!((PHYSICS==1)&&(MODE==2))&&
		   (RTM_ILLUM!=0||RTM_ILLUM_EPS!=0.0f||RTM_IMAGE_IMPEDANCE!=0||RTM_IMAGE_LAPLACE!=0)){
			err(" A-1 records 150-153 (RTM_ILLUM, RTM_ILLUM_EPS, RTM_IMAGE_IMPEDANCE, RTM_IMAGE_LAPLACE) must be 0 outside the M9 elastic P/SV migration (PHYSICS=1, MODE=2). ");
		}
		/* A-2 records 154-159 likewise. */
		if(!((PHYSICS==1)&&(MODE==2))&&
		   (LSRTM_ITER!=0||RTM_DATA_RESIDUAL!=0||LSRTM_PRECOND!=0||LSRTM_RECTAPER_RADIUS!=0.0f
		    ||LSRTM_RECTAPER_FLOOR!=0.0f||LSRTM_PRECOND_EPS!=0.0f
		    ||RTM_TOPMUTE!=0||RTM_TOPMUTE_THRESHOLD!=0.0f||RTM_TOPMUTE_SHIFT!=0.0f||RTM_TOPMUTE_TAPER!=0.0f)){
			err(" A-2 records 154-163 (LSRTM_ITER, RTM_DATA_RESIDUAL, LSRTM_PRECOND, LSRTM_RECTAPER_RADIUS, LSRTM_RECTAPER_FLOOR, LSRTM_PRECOND_EPS, RTM_TOPMUTE, RTM_TOPMUTE_THRESHOLD, RTM_TOPMUTE_SHIFT, RTM_TOPMUTE_TAPER) must be 0 outside the M9 elastic P/SV migration (PHYSICS=1, MODE=2). ");
		}
		/* B4-W records 187-195 likewise. */
		{
			extern int RTM_WINDOW, LSRTM_CONTROL_STRIDE, RTM_QC_STRIDE;
			extern float RTM_OFFSET_MIN, RTM_OFFSET_MAX, RTM_OFFSET_TAPER;
			extern float RTM_SHIFT_SLOPE, RTM_SHIFT_KNEE, RTM_SHIFT_MAX;
			if(!((PHYSICS==1)&&(MODE==2))&&
			   (RTM_WINDOW!=0||LSRTM_CONTROL_STRIDE!=0||RTM_QC_STRIDE!=0||RTM_OFFSET_MIN!=0.0f
			    ||RTM_OFFSET_MAX!=0.0f||RTM_OFFSET_TAPER!=0.0f||RTM_SHIFT_SLOPE!=0.0f
			    ||RTM_SHIFT_KNEE!=0.0f||RTM_SHIFT_MAX!=0.0f)){
				err(" B4-W records 187-195 (RTM_WINDOW, RTM_OFFSET_MIN, RTM_OFFSET_MAX, RTM_OFFSET_TAPER, RTM_SHIFT_SLOPE, RTM_SHIFT_KNEE, RTM_SHIFT_MAX, LSRTM_CONTROL_STRIDE, RTM_QC_STRIDE) must be 0 outside the M9 elastic P/SV migration (PHYSICS=1, MODE=2). ");
			}
		}
		/* A-3 records 164-168 likewise. */
		if(!((PHYSICS==1)&&(MODE==2))&&
		   (RFWI_ITER!=0||RFWI_SMOOTH!=0.0f||RFWI_PARAM!=0||RFWI_STEP!=0.0f||RFWI_CGLS!=0)){
			err(" A-3 records 164-168 (RFWI_ITER, RFWI_SMOOTH, RFWI_PARAM, RFWI_STEP, RFWI_CGLS) must be 0 outside the M9 elastic P/SV migration (PHYSICS=1, MODE=2). ");
		}

		/* The historical PSV impedance parameterization has no defined
		 * model-input/file contract.  Reject it at the common validated
		 * configuration gate before any PSV model or propagation code runs. */
		if((PHYSICS==1)&&(INVMAT1==2)){
			err(" PSV INVMAT1=2 (Zp/Zs/rho impedance parameterization) is unsupported: the legacy PSV model-input/file contract is undefined. Use PSV INVMAT1=1 or INVMAT1=3 where applicable. ");
		}

		printf("\n **Message from check_model_phys (printed by PE %d):\n",MYID);
		printf("\n");
		printf(" -----------------------  DENISE operation mode  ----------------------\n");		
		switch (MODE){
		case 0 :
			printf(" MODE=%d: Only forward modeling is applied.\n",MODE);
			break;
		case 1 :
			printf(" MODE=%d: Time-domain FWI is applied.\n",MODE);
			break;
		case 2 :
			printf(" MODE=%d: Elastic Reverse Time Migration RTM is applied.\n",MODE);
			break;
		case 3 :
			printf(" MODE=%d: Calculate FD-based gradient.\n",MODE);
			break;

		default:
			err(" Sorry, DENISE operation MODE unkown ! ");
		}
		
		printf("\n\n");

		printf(" -----------------------  DENISE Physics  ----------------------\n");		

		switch (PHYSICS){
		case 1 :
			printf(" PHYSICS=%d: Solve 2D isotropic elastic PSV problem.\n",PHYSICS);
			break;
		case 2 :
			printf(" PHYSICS=%d: Solve 2D acoustic problem.\n",PHYSICS);
			break;
		case 3 :
			printf(" PHYSICS=%d: Solve 2D elastic PSV VTI problem.\n",PHYSICS);
			break;
		case 4 :
			printf(" PHYSICS=%d: Solve 2D elastic PSV TTI problem.\n",PHYSICS);
			break;
		case 5 :
			printf(" PHYSICS=%d: Solve 2D isotropic elastic SH problem.\n",PHYSICS);
			break;

		default:
			err(" Ups, you are obviously in a parallel universe: PHYSICS unkown - call 07700 900461 ! ");
		}

		printf("\n\n");

        }
}
