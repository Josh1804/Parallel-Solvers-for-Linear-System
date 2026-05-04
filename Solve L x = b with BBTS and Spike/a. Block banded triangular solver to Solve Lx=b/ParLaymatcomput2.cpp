#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>

#include "mmio.h"
#include "ParLaymatcomput.h"

// Include ParlayLib (adjust the path if needed)
#include "parlaylib/include/parlay/primitives.h"
#include "parlaylib/include/parlay/parallel.h"
#include "parlaylib/include/parlay/sequence.h"
#include "parlaylib/include/parlay/utilities.h"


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
	double **val = (double **)malloc(dim * sizeof(double *));
	parlay::parallel_for(0, (size_t)dim, [&](size_t i) {
		val[i] = (double *)malloc(dim * sizeof(double));
		for (int j = 0; j < dim; j++)
			val[i][j] = A[j][i];
	});
	return val;
}

// CSweep: Column-sweep method for unit lower triangular system
// tag means whether implement through parallel
double *cSweep(double **L, double *f, int *row, int chunk, bool tag)
{
	int i, j, n;
	double *val;
	val = (double *)malloc(*row * sizeof(double));
	for (i = 0; i < *row; i++)
	{
		val[i] = f[i];
		if (tag)
		{
			int row_val = *row;
			parlay::parallel_for((size_t)(i + 1), (size_t)row_val, [&](size_t j) {
				f[j] -= f[i] * L[j][i];
			});
		}
		else
		{
			for (j = i + 1; j < *row; j++)
				f[j] -= f[i] * L[j][i];
		}
	}
	return val;
}

// Given the size and location to generate the submatrix.
double **matSplit(double **L, int i0, int j0, int m, int n, char tag)
{
	double **val = (double **)calloc(m, sizeof(double *));
	parlay::parallel_for(0, (size_t)m, [&](size_t i) {
		val[i] = (double *)calloc(n, sizeof(double));
		if (tag == true)
		{
			for (int j = 0; j < n; j++)
				if ((int)i == j)
					val[i][j] = 1;
				else if ((int)i > j)
					val[i][j] = L[(int)i - j - 1][j + j0];
		}
		else
		{
			for (int j = 0; j < n; j++)
				if ((int)i <= j)
					val[i][j] = L[m - 1 + (int)i - j][j + j0];
		}
	});
	return val;
}

// Given the size and location to generate the subvector.
double *vecSplit(double *f, int i0, int m)
{
	double *val = (double *)calloc(m, sizeof(double));
	parlay::parallel_for(0, (size_t)m, [&](size_t i) {
		val[i] = f[i + i0];
	});
	return val;
}

void matMerge(double ***L, int v, int wid, double **M)
{
	int num = (int)exp2(v) - 1;
	parlay::parallel_for(0, (size_t)num, [&](size_t k) {
		for (int i = 0; i < wid; i++)
			for (int j = 0; j < wid; j++)
				M[i + k * wid][j] = L[k][i][j];
	});
}

void vecMerge(double **f, int v, int wid, double *val)
{
	int num = (int)exp2(v);
	parlay::parallel_for(0, (size_t)num, [&](size_t k) {
		for (int i = 0; i < wid; i++)
			val[i + k * wid] = f[k][i];
	});
}

void vecCombine(double **L, double *f, int dim, int x, int wid, int r, int chunk)
{
	int m0 = 2 * r * x * wid;
	double *v = (double *)calloc(dim, sizeof(double));
	parlay::parallel_for(0, (size_t)(wid * x), [&](size_t i) {
		for (int j = 0; j < wid; j++)
			v[i + m0 + wid * x] += L[i + (2 * r) * wid * x][j] * f[j + (2 * r) * wid * x];
	});
	parlay::parallel_for((size_t)(x * wid), (size_t)(2 * x * wid), [&](size_t i) {
		f[i + m0] -= v[i + m0];
	});
	free(v);
}

void matCombine(double **L, double **C, int dim, int x, int wid, int r, int chunk)
{
	int m0 = 2 * (r - 1) * x * wid;
	parlay::parallel_for(0, (size_t)(wid * x), [&](size_t i) {
		for (int j = 0; j < wid; j++)
			C[i + m0][j] = L[i + (2 * r - 1) * wid * x][j];
	});
	parlay::parallel_for(0, (size_t)(wid * x), [&](size_t i) {
		for (int k = 0; k < wid; k++)
			for (int j = 0; j < wid; j++)
				C[i + m0 + wid * x][j] -= L[i + (2 * r) * wid * x][k] * L[k + (2 * r - 1) * wid * x][j];
	});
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
		parlay::parallel_for(0, (size_t)(dim - wid), [&](size_t j) {
			G[i][j] = (double *)calloc(wid, sizeof(double));
		});
	}
	parlay::parallel_for(0, (size_t)num, [&](size_t i) {
		fpar[i] = vecSplit(f, i * wid, wid);
		Ls[0][i] = matSplit(L, 0, i * wid, wid, wid, true);
		if ((int)i != num - 1)
		{
			Rs[0][i] = matSplit(L, 0, i * wid, wid, wid, false);
			Rs[1][i] = matTrans(Rs[0][i], wid);
			Gs[1][i] = (double **)calloc(wid, sizeof(double *));
			for (int j = 0; j < wid; j++)
			{
				Gs[1][i][j] = (double *)calloc(wid, sizeof(double));
			}
		}
	});
	// Step 1
	fpar[0] = cSweep(Ls[0][0], fpar[0], &wid, chunk, true);
	// Step 2-4
	parlay::parallel_for(1, (size_t)num, [&](size_t i) {
		fpar[i] = cSweep(Ls[0][i], fpar[i], &wid, chunk, false);
		for (int j = 0; j < wid; j++)
			Gs[1][i - 1][j] = cSweep(Ls[0][i], Rs[1][i - 1][j], &wid, chunk, false);
		Gs[0][i - 1] = matTrans(Gs[1][i - 1], wid);
	});
	// Step 5-10
	matMerge(Gs[0], v, wid, G[0]);
	vecMerge(fpar, v, wid, val);
	for (k = 1; k < v; k++)
	{
		// Step 6 update f with the last half part
		x = (int)exp2(k - 1);
		vecCombine(G[(k - 1) % 2], val, dim, x, wid, 0, chunk);
		int loop_end = (int)exp2(v - k);
		for (j = 1; j < loop_end; j++)
		{
			vecCombine(G[(k - 1) % 2], val, dim, x, wid, j, chunk);
			matCombine(G[(k - 1) % 2], G[k % 2], dim, x, wid, j, chunk);
		}
	}
	vecCombine(G[(v - 1) % 2], val, dim, (int)exp2(v - 1), wid, 0, chunk);
	return val;
}
