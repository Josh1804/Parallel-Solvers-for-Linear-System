// Basic Matrix Calculation
double **matTrans(double **A, int dim);
double **matSplit(double **L, int i0, int j0, int m, int n, char tag);
double *vecSplit(double *f, int i0, int m);
void matMerge(double ***L, int v, int wid, double **M);
void vecMerge(double **f, int v, int wid, double *val);

// Matrix Algorithm
double *cSweep(double **L, double *f, int *row, int chunk, bool tag);
void vecCombine(double **L, double *f, int dim, int x, int wid, int r, int chunk);
void matCombine(double **L, double **C, int dim, int x, int wid, int r, int chunk);
double *BBTS(double **L, double *f, int dim, int wid, int chunk, int core, int tid);