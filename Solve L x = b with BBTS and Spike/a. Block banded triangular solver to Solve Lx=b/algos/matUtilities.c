#include <stdio.h>
// #include <stdlib.h>

#include "mmio.h"
#include "matUtilities.h"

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