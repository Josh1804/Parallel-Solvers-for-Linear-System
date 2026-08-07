#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <omp.h>
#include <math.h>
#include <string.h>

#include "mmio.h"
#include "matUtilities.h"
#include "matAlgs.h"

// const int WID = 64;

int main(int argc, char *argv[]) {
  int chunk, nthreads, tid, WID;
  int i, j, row[1], col[1], len[1];
  double **A, *b, *x;
  FILE *f1, *f2, *f3;
  MM_typecode matcode;
  bool parlay = false;

  /* Inputs Judgement */
  if (argc < 3) {
    fprintf(stderr, "Usage: %s missing input data!\n", argv[0]);
    exit(1);
  }
  else if (argc < 4) {
    fprintf(stderr, "Usage: %s missing output file!\n", argv[0]);
    exit(1);
  }
  else if (argc < 5) {
    fprintf(stderr, "Usage: %s missing band width!\n", argv[0]);
    exit(1);
  }
  else {
    if ((f1 = fopen(argv[1], "r")) == NULL) {
      fprintf(stderr, "File: %s could not open %s!\n", argv[0], argv[1]);
      exit(1);
    }
    if ((f2 = fopen(argv[2], "r")) == NULL) {
      fprintf(stderr, "File: %s could not open %s!\n", argv[0], argv[2]);
      exit(1);
    }
    if ((f3 = fopen(argv[3], "w")) == NULL) {
      fprintf(stderr, "File: %s could not open %s!\n", argv[0], argv[3]);
      exit(1);
    }
   WID = atoi(argv[4]);
   
  //  Check requriements for paralelization 
   if (argc > 5) {
      // what if they use -parlay with more inputs 
      // what if they don't use either -parlay or the -omps
      if (strcmp(argv[5], "-parlay")) {
         parlay = true;
      }
      else if (strcmp(argv[5], "-omp") || strcmp(argv[5], "-omp-dyn")) {
        chunk = atoi(argv[5]);
        nthreads = atoi(argv[6]);
        omp_set_num_threads(nthreads);
      }
      else {
        fprintf(stderr, "Usage: %s incorrect parameters!\n", argv[0], argv[3]);
      }
    }
  }

/* Read Input File */
// printf("Reading...\n");
A = readBandedMatrix(f1, &matcode, row, col, len, WID);
b = readVector(f2, &matcode, row);
// printf("Runing...\n");
// Algorithm 3.3: Block Banded Triangular solver
double tic = omp_get_wtime();
x = BBTS(A, b, *row, WID, chunk, nthreads, tid);
double toc = omp_get_wtime();
printf("Time = %.16f seconds\n", toc - tic);
fileWrite(f3, row, x, &matcode);
return 0;
}
