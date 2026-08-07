double **readBandedMatrix(FILE *f, MM_typecode *matcode, int *row, int *col, int *nz, int wid);
double **readMatrix(FILE *f, MM_typecode *matcode, int *row, int *col);
double *readVector(FILE *f, MM_typecode *matcode, int *row);
void fileWrite(FILE *f, int *row, double *C, MM_typecode *matcode);
void threadReport(int *row, int tid, int i);
