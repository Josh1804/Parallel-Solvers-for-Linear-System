#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <omp.h>
#include <math.h>

#include "mmio.h"
#include "matcomput.h"

double **readBandedMatrix(FILE *f, MM_typecode *matcode, int *row, int *col, int *nz, int wid)
{
	int i, j, ret_code, m, n;
	double **val, value;
	if (mm_read_banner(f, matcode) != 0)
	{
		printf("Could not process Matrix Market banner.\n");
		exit(1);
	}
	if ((ret_code = mm_read_mtx_crd_size(f, row, col, nz)) != 0)
		exit(1);
	val = (double **)malloc(wid * sizeof(double *));
	for (i = 0; i < wid; i++)
		val[i] = (double *)malloc(*col * sizeof(double));
	for (i = 0; i < *nz; i++)
	{
		fscanf(f, "%d %d  %lf\n", &m, &n, &value);
		if (m == n)
			continue;
		val[m - n - 1][n - 1] = value;
		// int band_idx = m - n - 1;
		// if (band_idx >= 0 && band_idx < wid && n >= 0 && n < *col){
		// 	val[band_idx][n - 1] = value;
		// }
		// else if (band_idx > wid){
		// 	printf("uh oh\n");
		// }
	}
	if (f != stdin)
		fclose(f);
	return val;
}

double **readMatrix(FILE *f, MM_typecode *matcode, int *row, int *col)
{
	int i, j, ret_code;
	double **val;
	if (mm_read_banner(f, matcode) != 0)
	{
		printf("Could not process Matrix Market banner.\n");
		exit(1);
	}
	if ((ret_code = mm_read_mtx_array_size(f, row, col)) != 0)
		exit(1);
	val = (double **)malloc(*row * sizeof(double *));
	for (i = 0; i < *row; i++)
		val[i] = (double *)malloc(*col * sizeof(double));
	for (j = 0; j < *col; j++)
		for (i = 0; i < *row; i++)
			fscanf(f, "%lf", &val[i][j]);
	if (f != stdin)
		fclose(f);
	return val;
}

double *readVector(FILE *f, MM_typecode *matcode, int *row)
{
	int i, col, ret_code;
	double *val;
	if (mm_read_banner(f, matcode) != 0)
	{
		printf("Could not process Matrix Market banner.\n");
		exit(1);
	}
	if ((ret_code = mm_read_mtx_array_size(f, row, &col)) != 0)
		exit(1);
	val = (double *)malloc(*row * sizeof(double));

	for (i = 0; i < *row; i++)
		fscanf(f, "%lf", &val[i]);
	if (f != stdin)
		fclose(f);
	return val;
}

void fileWrite(FILE *f, int *row, double *C, MM_typecode *matcode)
{
	int i, j;
	mm_write_banner(f, *matcode);
	fprintf(f, "%%vector x\n");
	mm_write_mtx_array_size(f, *row, 1);
	for (i = 0; i < *row; i++)
		fprintf(f, "%.16e\n", C[i]);
	fclose(f);
}

void threadReport(int *row, int tid, int i)
{
	int limit = *row / 100 + 1;
	if (i % limit == 0)
	{
		if (tid < 10)
			printf(" Core 0%d: %d %% complete!\n", tid, i / limit);
		else
			printf(" Core %d: %d %% complete!\n", tid, i / limit);
	}
}

double **matTrans(double **A, int dim)
{
	int i, j;
	double **val;
	val = (double **)malloc(dim * sizeof(double *));
	for (i = 0; i < dim; i++)
	{
		val[i] = (double *)malloc(dim * sizeof(double));
		for (j = 0; j < dim; j++)
			val[i][j] = A[j][i];
	}
	return val;
}

// CSweep: Column-sweep method for unit lower triangular system
// tag means whether implement through parallel
double *cSweep(double **L, double *f, int *row, int chunk, bool tag)
{
	int i, j, n, tid, nthreads;
	double *val;
	val = (double *)malloc(*row * sizeof(double));
	for (i = 0; i < *row; i++)
	{
		val[i] = f[i];
		if (tag)
		{
#pragma omp parallel shared(L, f, i) private(j, tid)
			{
#pragma omp for schedule(static, chunk)
				for (j = i + 1; j < *row; j++)
					f[j] -= f[i] * L[j][i];
			}
		}
		else
		{
			for (j = i + 1; j < *row; j++)
				f[j] -= f[i] * L[j][i];
		}
	}
	return val;
}

// double DTS(double **L, double *f, int *row, int chunk, bool tag){
// 	int i, j, k, n, tid, nthreads;
// 	n = log2(*row);
// 	// Initialize structure for M_i's 
// 	double ***val;
// 	val = (double ***)calloc(ceil(n/exp2(*row+1)), sizeof(double**));
// 	for (i = 0; i < ceil(n/exp2(*row+1)); i++){
// 		val[i] = (double **)calloc(*row, sizeof(double*));
// 		for (j = 0; j < *row; i++){
// 			val[i][j] = (double *)calloc(*row, sizeof(double));
// 		}
// 	}

// 	for (i = 0; i < *row; i++){
// 		for (j = i + 1; j < *row; j++){
// 			val[0][j][i] = L[j][i];
// 		}
// 	}

// 	for (i = 0; i < n; i++){
// 		for (j = 1; j < *row; j++){
// 			f[j] -= f[0] * L[j][0];
// 		}
// 		if (tag)
// 		{
// #pragma omp parallel shared(L, f, i) private(j, tid)
// 			{
// #pragma omp for schedule(static, chunk)
// 				for (j = i + 1; j < *row; j++)
// 					f[j] -= f[i] * L[j][i];
// 			}
// 		}
// 		else
// 		{
// 			for (k = 1; k < ceil(n/exp2(i+1)); k++){

// 			}
// 		}
// 	}
// }

// Given the size and location to generate the submatrix.
double **matSplit(double **L, int i0, int j0, int m, int n, char tag)
{
	int i, j;
	double **val;
	val = (double **)calloc(m, sizeof(double *));
	for (i = 0; i < m; i++)
	{
		val[i] = (double *)calloc(n, sizeof(double));
		if (tag == true)
		{
			for (j = 0; j < n; j++)
				if (i == j)
					val[i][j] = 1;
				else if (i > j)
					val[i][j] = L[i - j - 1][j + j0];
		}
		else
		{
			for (j = 0; j < n; j++)
				if (i <= j)
					val[i][j] = L[m - 1 + i - j][j + j0];
		}
	}
	return val;
}

// Given the size and location to generate the subvector.
double *vecSplit(double *f, int i0, int m)
{
	int i;
	double *val;
	val = (double *)calloc(m, sizeof(double));
	for (i = 0; i < m; i++)
		val[i] = f[i + i0];
	return val;
}

void matMerge(double ***L, int v, int wid, double **M)
{
	int i, j, k;
	int num = exp2(v) - 1;
	for (k = 0; k < num; k++)
		for (i = 0; i < wid; i++)
			for (j = 0; j < wid; j++)
				M[i + k * wid][j] = L[k][i][j];
}

void vecMerge(double **f, int v, int wid, double *val)
{
	int i, k;
	int num = exp2(v);
	for (k = 0; k < num; k++)
		for (i = 0; i < wid; i++)
			val[i + k * wid] = f[k][i];
}

void vecCombine(double **L, double *f, int dim, int x, int wid, int r, int chunk)
{
	int i, j;
	double *v;
	int m0 = 2 * r * x * wid;
	v = (double *)calloc(dim, sizeof(double));
// #pragma omp parallel shared(L, f, v, m0, x, wid) private(i, j)
	// {
// #pragma omp for schedule(static, chunk)
		for (i = 0; i < wid * x; i++)
			for (j = 0; j < wid; j++)
				v[i + m0 + wid * x] += L[i + (2 * r) * wid * x][j] * f[j + (2 * r) * wid * x];
// #pragma omp for schedule(static, chunk)
// should only check second half ... no need to loop through all of it
		for (i = x*wid; i < 2 * x * wid; i++)
			f[i + m0] -= v[i + m0];
	// }
	free(v);
}

void matCombine(double **L, double **C, int dim, int x, int wid, int r, int chunk)
{
	int i, j, k;
	int m0 = 2 * (r - 1) * x * wid;
// #pragma omp parallel shared(L, C, m0, r, x, wid) private(i, j, k)
	// {
// #pragma omp for schedule(static, chunk)
		for (i = 0; i < wid * x; i++)
			for (j = 0; j < wid; j++)
				C[i + m0][j] = L[i + (2 * r - 1) * wid * x][j];
// #pragma omp for schedule(static, chunk)
		for (i = 0; i < wid * x; i++)
			for (k = 0; k < wid; k++)
				for (j = 0; j < wid; j++)
					C[i + m0 + wid * x][j] -= L[i + (2 * r) * wid * x][k] * L[k + (2 * r - 1) * wid * x][j];
	// }
}

double *BBTS(double **L, double *f, int dim, int wid, int chunk, int core, int tid)
{
	int i, j, k, v, x, num;
	double **fpar, *val, **G[2];
	// Dim0|1: ori|inverse, dim2: order; Dim3/4: Col/Row
	double ***Gs[2], ***Rs[2], ***Ls[2];
	num = dim / wid;
	v = log2(num);
	fpar = (double **)calloc(num, sizeof(double *));
	val = (double *)calloc(dim, sizeof(double));
	for (i = 0; i < 2; i++)
	{
		Ls[i] = (double ***)calloc(num, sizeof(double **));
		Gs[i] = (double ***)calloc(num, sizeof(double **));
		Rs[i] = (double ***)calloc(num, sizeof(double **));
		G[i] = (double **)calloc(dim - wid, sizeof(double *));
		for (j = 0; j < dim - wid; j++)
			G[i][j] = (double *)calloc(wid, sizeof(double));
	}
	for (i = 0; i < num; i++)
	{
		fpar[i] = vecSplit(f, i * wid, wid);
		Ls[0][i] = matSplit(L, 0, i * wid, wid, wid, true);
		if (i != num - 1)
		{
			Rs[0][i] = matSplit(L, 0, i * wid, wid, wid, false);
			Rs[1][i] = matTrans(Rs[0][i], wid);
			for (j = 0; j < wid; j++)
			{
				Gs[1][i] = (double **)calloc(wid, sizeof(double *));
			}
		}
	}
	// Step 1
	fpar[0] = cSweep(Ls[0][0], fpar[0], &wid, chunk, false);
// Step 2-4
// #pragma omp parallel shared(fpar, Ls, Rs, Gs, core, chunk) private(tid, i, j, k)
// 	{
// #pragma omp for schedule(static, chunk)
		for (i = 1; i < num; i++)
		{
			fpar[i] = cSweep(Ls[0][i], fpar[i], &wid, chunk, false);
			for (j = 0; j < wid; j++)
				Gs[1][i - 1][j] = cSweep(Ls[0][i], Rs[1][i - 1][j], &wid, chunk, false);
			Gs[0][i - 1] = matTrans(Gs[1][i - 1], wid);
		}
	// }
	// Step 5-10
	matMerge(Gs[0], v, wid, G[0]);
	vecMerge(fpar, v, wid, val);
	for (k = 1; k < v; k++)
	{
		// Step 6 update f with the last half part
		x = exp2(k - 1);
		vecCombine(G[(k - 1) % 2], val, dim, x, wid, 0, chunk);
		for (j = 1; j < exp2(v - k); j++)
		{
			vecCombine(G[(k - 1) % 2], val, dim, x, wid, j, chunk);
			matCombine(G[(k - 1) % 2], G[k % 2], dim, x, wid, j, chunk);
		}
	}
	vecCombine(G[(v - 1) % 2], val, dim, exp2(v - 1), wid, 0, chunk);
	return val;
}
