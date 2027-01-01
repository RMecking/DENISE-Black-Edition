/*------------------------------------------------------------------------
 *   Read multiple source wavelets from SU file                                  
 *   
 *   Kiel, 17.02.2018
 *  ----------------------------------------------------------------------*/
#include "fd.h"
#include "segy.h"

void  wavelet_su(int comp, float **section, int nsrc, int ns, int nsrc_loc, float ** srcpos_loc){

	/* declaration of extern variables */	
	extern char SIGNAL_FILE[STRING_SIZE];
        char data[STRING_SIZE];	
	float ** signals;
        FILE *fpdata;
		
	sprintf(data,"%s_shot%d.su",SIGNAL_FILE,comp);		
	
	signals = fmatrix(1,nsrc,1,ns);
	
	/*printf("%s\n",data);*/
	
	fpdata = fopen(data,"r");
        if (fpdata==NULL) err(" Source wavelet file could not be opened !");
        
	/* declaration of local variables */
	int i,j,l,pick_src;
	segy tr;
	char message[STRING_SIZE2];

	/* samples of a trace in segy.h */
	if (ns > SU_NFLTS) err(" wavelet_su: too many time steps for a source wavelet in SU format (at most 60768) !");

	/* read all source wavelets */
	for(l=1;l<=nsrc;l++){        /* SEGY (without file-header) */
                        
		if (fread(&tr,240,1,fpdata)!=1) {
		    snprintf(message,sizeof(message)," Source wavelet file %s: trace %d of %d is missing !",data,l,nsrc);
		    err(message);
		}
		/* 0: the header does not state the length */
		if ((tr.ns!=0) && (tr.ns!=ns)) {
		    snprintf(message,sizeof(message)," Source wavelet file %s: trace %d holds %d samples, the run needs %d !",data,l,(int)tr.ns,ns);
		    err(message);
		}
		if (fread(tr.data,4,ns,fpdata)!=(size_t)ns) {
		    snprintf(message,sizeof(message)," Source wavelet file %s: trace %d is shorter than the %d samples of the run !",data,l,ns);
		    err(message);
		}

		/* the first sample is set to 0, the others are taken from the file */
		signals[l][1]=0.0;
		for(j=1;j<ns;j++){
	            signals[l][j+1]=tr.data[j];
		}
	}

	fclose(fpdata);
	
	for (l=1;l<=nsrc_loc;l++) {	
	
		pick_src = (int)srcpos_loc[3][l];
		/* printf("pick_src = %d of %d shots \n",pick_src,nsrc); */
	
	        for(j=1;j<=ns;j++){			  
		    section[l][j] = signals[pick_src][j];
	        }
		
	}
			
	free_matrix(signals,1,nsrc,1,ns);
	
}
