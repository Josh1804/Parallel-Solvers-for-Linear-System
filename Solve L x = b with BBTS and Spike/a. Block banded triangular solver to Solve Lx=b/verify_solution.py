#!/usr/bin/env python3
"""
Verify the solution by comparing computed x with expected x and computing residuals.
"""

import numpy as np
from scipy.sparse import coo_matrix

def read_matrix_market_matrix(filename):
    """Read a sparse matrix from Matrix Market format."""
    with open(filename, 'r') as f:
        # Skip banner and comments
        for line in f:
            if not line.startswith('%'):
                break
        
        # Parse size
        m, n, nnz = map(int, line.split())
        
        row, col, data = [], [], []
        for line in f:
            i, j, v = line.split()
            row.append(int(i) - 1)  # Convert to 0-indexed
            col.append(int(j) - 1)
            data.append(float(v))
    
    return coo_matrix((data, (row, col)), shape=(m, n))

def read_matrix_market_vector(filename):
    """Read a vector from Matrix Market format."""
    with open(filename, 'r') as f:
        # Skip banner and comments
        for line in f:
            if not line.startswith('%'):
                break
        
        # Parse size
        m, n = map(int, line.split())
        
        data = []
        for line in f:
            data.append(float(line.strip()))
    
    return np.array(data)

# Read data
print("Reading data files...")
L = read_matrix_market_matrix('matrix.mtx').tocsr()
b = read_matrix_market_vector('vector.mtx')
x_computed = read_matrix_market_vector('x.mtx')
x_expected = read_matrix_market_vector('solution.mtx')

print(f"\nMatrix L: {L.shape}, nnz={L.nnz}")
print(f"Vector b: {len(b)}")
print(f"Vector x (computed): {len(x_computed)}")
print(f"Vector x (expected): {len(x_expected)}")

# Check if L is lower triangular
lower_tri = np.all(L.toarray() == np.tril(L.toarray()))
print(f"\nIs L lower triangular? {lower_tri}")

# Compute residual: r = b - L*x_computed
r_computed = b - L.dot(x_computed)
residual_computed = np.linalg.norm(r_computed)
relative_residual_computed = residual_computed / np.linalg.norm(b)

print(f"\n--- Solution verification ---")
print(f"||b - L*x_computed|| = {residual_computed:.6e}")
print(f"||b - L*x_computed|| / ||b|| = {relative_residual_computed:.6e}")

# Compute residual with expected solution
r_expected = b - L.dot(x_expected)
residual_expected = np.linalg.norm(r_expected)
relative_residual_expected = residual_expected / np.linalg.norm(b)

print(f"\n--- Expected solution verification ---")
print(f"||b - L*x_expected|| = {residual_expected:.6e}")
print(f"||b - L*x_expected|| / ||b|| = {relative_residual_expected:.6e}")

# Compare solutions
solution_diff = np.linalg.norm(x_computed - x_expected)
relative_diff = solution_diff / np.linalg.norm(x_expected)

print(f"\n--- Solution comparison ---")
print(f"||x_computed - x_expected|| = {solution_diff:.6e}")
print(f"||x_computed - x_expected|| / ||x_expected|| = {relative_diff:.6e}")

print(f"\nFirst 10 computed values: {x_computed[:10]}")
print(f"First 10 expected values: {x_expected[:10]}")
print(f"First 10 differences:     {x_computed[:10] - x_expected[:10]}")
