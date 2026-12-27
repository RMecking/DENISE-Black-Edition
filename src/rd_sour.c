/*------------------------------------------------------------------------
 *   Read extern source wavelet                                26 Mar 1997
 *
 *  written by T. Bohlen
 *  ----------------------------------------------------------------------*/

#include "fd.h"

float *rd_sour(int *nts,FILE* fp_source){

	/* local variables */
	float *psource, value;
	int i;
	char message[256];

	if (fp_source==NULL) err(" Source file could no be opened !");
	/* fscanf(fp_source,"%i", nts); */
        *nts=0;
        while (fscanf(fp_source,"%e",&value)==1) ++(*nts);
        if (!feof(fp_source)){
                snprintf(message,sizeof(message)," Signal file (QUELLART 3): after %d values there is something other than a number. ",*nts);
                err(message);
        }
        rewind(fp_source);
			/*printf(" Number of samples (nts) in source file: %i\n",*nts);*/
		  
	psource=vector(1,*nts);
	for (i=1;i<=*nts;i++) fscanf(fp_source,"%e\n",&psource[i]);
	fclose(fp_source);
	return psource;
}
