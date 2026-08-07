    #include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <omp.h>
#include <math.h>

#include "mmio.h"
#include "OMPmatcomput_Dynamic.h"

// const int WID = 8;

int main(int argc, char *argv[])
{
    int ret_code, chunk, nthreads, tid, WID;
    int i, j, row[1], col[1], len[1];
    double **A, *b, *x;
    FILE *f1, *f2, *f3;
    MM_typecode matcode;
    // chunk = 32;
    // nthreads = 4;
    // tid = 0;
    // omp_set_num_threads(nthreads);
    // printf("Number of Threads: %d\n", nthreads);

    /* Input File Judgement */
    if (argc < 6) {
        fprintf(stderr, "Usage: %s missing input data!\n", argv[0]);
        exit(1);
    }
    else {
        if ((f1 = fopen(argv[1], "r")) == NULL)
            exit(1);
        if ((f2 = fopen(argv[2], "r")) == NULL)
            exit(1);
        if ((f3 = fopen(argv[3], "w")) == NULL)
            exit(1);
        WID = atoi(argv[4]);
        chunk = atoi(argv[5]);
        nthreads = atoi(argv[6]);
        omp_set_num_threads(nthreads);
    }
    /* Read Input File */
    // printf("Reading...\n");
    A = readBandedMatrix(f1, &matcode, row, col, len, WID);
    b = readVector(f2, &matcode, row);
    // printf("Runing...\n");
    // Algorithm 3.3: Block Banded Triangular solver
    double  tic = omp_get_wtime();
    x = BBTS(A, b, *row, WID, chunk, nthreads, tid);
    double  toc = omp_get_wtime();
    printf("Time = %.16f seconds\n", toc - tic);
    fileWrite(f3, row, x, &matcode);
    return 0;
}
