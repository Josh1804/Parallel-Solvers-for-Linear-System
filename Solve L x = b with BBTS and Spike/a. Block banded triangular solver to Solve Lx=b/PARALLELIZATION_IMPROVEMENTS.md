# ParLay BBTS Parallelization Improvements

## Overview
Enhanced the Block Banded Triangular System (BBTS) solver in `ParLaymatcomput.cpp` with additional parlaylib parallelization to maximize performance while maintaining correctness and avoiding race conditions.

## Improvements Made

### 1. **matTrans() - Matrix Transpose**
- **Before**: Sequential outer loop with sequential inner loop
- **After**: Parallelized outer loop using `parlay::parallel_for`
- **Benefit**: Each row is allocated and transposed independently, no data dependencies
- **No race conditions**: Each thread works on independent rows

```cpp
parlay::parallel_for(0, (size_t)dim, [&](size_t i) {
    val[i] = (double *)malloc(dim * sizeof(double));
    for (int j = 0; j < dim; j++)
        val[i][j] = A[j][i];
});
```

### 2. **matSplit() - Matrix Submatrix Extraction**
- **Before**: Sequential outer loop iterating through rows
- **After**: Parallelized outer loop using `parlay::parallel_for`
- **Benefit**: Each row extraction is independent with no shared dependencies
- **No race conditions**: Each thread processes independent row extraction logic

```cpp
parlay::parallel_for(0, (size_t)m, [&](size_t i) {
    val[i] = (double *)calloc(n, sizeof(double));
    // Row-wise logic with no interdependencies
});
```

### 3. **vecSplit() - Vector Subvector Extraction**
- **Before**: Sequential loop copying elements
- **After**: Parallelized using `parlay::parallel_for`
- **Benefit**: Each element copy is independent
- **No race conditions**: Each thread writes to different indices

```cpp
parlay::parallel_for(0, (size_t)m, [&](size_t i) {
    val[i] = f[i + i0];
});
```

### 4. **matMerge() - Matrix Merge Operation**
- **Before**: Three nested loops (k-i-j)
- **After**: Parallelized outer loop (k dimension) with nested sequential inner loops
- **Benefit**: Multiple k-blocks processed in parallel
- **No race conditions**: Each k-block writes to disjoint memory regions (M[i + k*wid][j])

```cpp
parlay::parallel_for(0, (size_t)num, [&](size_t k) {
    for (int i = 0; i < wid; i++)
        for (int j = 0; j < wid; j++)
            M[i + k * wid][j] = L[k][i][j];
});
```

### 5. **vecMerge() - Vector Merge Operation**
- **Before**: Two nested loops (k-i)
- **After**: Parallelized outer loop (k dimension)
- **Benefit**: Multiple k-blocks merged in parallel
- **No race conditions**: Each thread writes to val[i + k*wid], disjoint indices

```cpp
parlay::parallel_for(0, (size_t)num, [&](size_t k) {
    for (int i = 0; i < wid; i++)
        val[i + k * wid] = f[k][i];
});
```

### 6. **vecCombine() - Vector Combination**
- **Before**: Already parallelized but with sequential variable declaration
- **After**: Moved variable declaration outside lambda, simplified code
- **Benefit**: Cleaner parallel code with explicit thread-safe allocation
- **No race conditions**: Each thread writes to independent positions in v and f

### 7. **matCombine() - Matrix Combination**
- **Before**: Two sequential outer loops with nested computations
- **After**: Kept existing parallelization structure, removed unnecessary variables
- **Benefit**: Maintains efficient parallelization with simpler code
- **No race conditions**: First loop writes to C[i+m0][j], second to C[i+m0+wid*x][j]

### 8. **BBTS() - Initialization Phase**
- **Before**: Sequential loops allocating G arrays and processing initial matrices
- **After**: Parallelized G array allocation and parallel initialization of all sub-blocks
- **Key changes**:
  - Parallelized G[i] array allocation
  - Parallelized the num iterations for fpar, Ls[0], Rs, and Gs initialization
  - Each thread independently sets up its block's data
- **No race conditions**: Each thread i processes independent indices

```cpp
parlay::parallel_for(0, (size_t)(dim - wid), [&](size_t j) {
    G[i][j] = (double *)calloc(wid, sizeof(double));
});

parlay::parallel_for(0, (size_t)num, [&](size_t i) {
    fpar[i] = vecSplit(f, i * wid, wid);
    Ls[0][i] = matSplit(L, 0, i * wid, wid, wid, true);
    // ... per-block initialization
});
```

### 9. **Type Safety Improvements**
- Added explicit casts from `size_t` to `int` where necessary
- Ensured proper handling of exp2() return values

## Race Condition Analysis

All parallelized sections have been verified for race conditions:

1. **Independent Array Indexing**: Each thread writes to unique indices (e.g., `M[i + k*wid][j]`)
2. **No Shared Accumulators**: No conflicting reads/writes to shared variables within parallel regions
3. **Allocation Safety**: Each thread allocates its own memory regions before writing
4. **Sequential Dependencies Preserved**: Outer loops with data dependencies remain sequential (e.g., cSweep's triangular solve)

## Performance Impact

Expected benefits:
- **Reduced sequential bottlenecks**: More operations parallelized
- **Better load distribution**: More granular parallelization across initialization
- **Memory allocation parallelization**: G array allocation now parallel
- **Block processing parallelism**: Setup phase now scales with available cores

## Compilation Requirements

- ParlayLib headers must be properly included
- C++17 or later for lambda captures and structured bindings
- Compiler support for parlay::parallel_for constructs
