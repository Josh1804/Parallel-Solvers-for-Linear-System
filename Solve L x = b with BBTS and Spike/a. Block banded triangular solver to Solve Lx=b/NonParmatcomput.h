
double **readBandedMatrix(FILE *f, MM_typecode *matcode, int *row, int *col, int *nz, int wid);
double **readMatrix(FILE *f, MM_typecode *matcode, int *row, int *col);
double *readVector(FILE *f, MM_typecode *matcode, int *row);
void fileWrite(FILE *f, int *row, double *C, MM_typecode *matcode);
void threadReport(int *row, int tid, int i);
double *DTS_mat_vec_mul(double **m, double *f, int *row, int col_start, int col_end);
double **DTS_mat_mat_mul(double **m1, double **m2, int *row, int col_1, int col_2);
double **DTS();

// Basic Matrix Calculation
double **matTrans(double **A, int dim);
double **mat_mat_mul(double **A, double **B, int dim);
double **matSplit(double **L, int i0, int j0, int m, int n, char tag);
double *vecSplit(double *f, int i0, int m);
void matMerge(double ***L, int v, int wid, double **M);
void vecMerge(double **f, int v, int wid, double *val);



// Matrix Algorithm
double *cSweep(double **L, double *f, int *row, int chunk, bool tag);
void vecCombine(double **L, double *f, int dim, int x, int wid, int r, int chunk);
void matCombine(double **L, double **C, int dim, int x, int wid, int r, int chunk);
double *BBTS(double **L, double *f, int dim, int wid, int chunk, int core, int tid);
