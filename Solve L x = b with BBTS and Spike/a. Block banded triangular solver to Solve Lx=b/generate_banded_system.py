#!/usr/bin/env python3
"""
Generate a banded lower triangular linear system and write it in Matrix Market format.
This script creates:
    1. A sparse banded lower triangular matrix (L) in Matrix Market format
    2. A right-hand side vector (b) in Matrix Market format
    3. The solution vector (x) for reference

Usage:
    python3 generate_banded_system.py [options]
    
Options:
    --size N           Matrix size (default: 1000)
    --bandwidth BW     Bandwidth of the banded matrix (default: 10)
    --matrix FILE      Output matrix filename (default: matrix.mtx)
    --vector FILE      Output vector filename (default: vector.mtx)
    --solution FILE    Output solution filename (default: solution.mtx)
"""

import argparse
import random
import numpy as np
from scipy.sparse import lil_matrix, coo_matrix

PRECISION = 1

def generate_banded_lower_triangular_matrix(n, bandwidth, seed=42):
    """
    Generate a banded lower triangular matrix.
    
    Parameters:
    -----------
    n : int
        Matrix size (n x n)
    bandwidth : int
        Bandwidth (number of diagonals to include below the main diagonal)
    seed : int
        Random seed for reproducibility
    
    Returns:
    --------
    coo_matrix : Sparse matrix in COO format
    """
    random.seed(seed)
    np.random.seed(seed)
    
    # Create a lower triangular banded matrix using lil_matrix (efficient for construction)
    matrix = lil_matrix((n, n), dtype=np.float64)
    
    for i in range(n):
        # Diagonal element (always included)
        matrix[i, i] = 1
        
        # Lower triangular elements within bandwidth
        start_col = max(0, i - bandwidth)
        for j in range(start_col, i):
            if random.random() < 0.7:  # 70% sparsity
                matrix[i, j] = round(random.uniform(-1, 1), PRECISION)
    
    # Convert to COO format
    return matrix.tocoo()


def write_matrix_market_matrix(filename, matrix):
    """
    Write a sparse matrix in Matrix Market format.
    
    Parameters:
    -----------
    filename : str
        Output filename
    matrix : coo_matrix
        Sparse matrix in COO format
    """
    with open(filename, 'w') as f:
        # Write banner
        f.write("%%MatrixMarket matrix coordinate real general\n")
        
        # Write comments (optional)
        f.write("%% Banded lower triangular matrix\n")
        
        # Write matrix size and number of non-zeros
        f.write(f"{matrix.shape[0]} {matrix.shape[1]} {matrix.nnz}\n")
        
        # Write matrix entries (1-indexed)
        for i, j, v in zip(matrix.row, matrix.col, matrix.data):
            f.write(f"{i+1} {j+1} {v:.16f}\n")
    
    print(f"Matrix written to {filename}")
    print(f"  Size: {matrix.shape[0]} x {matrix.shape[1]}")
    print(f"  Non-zeros: {matrix.nnz}")
    print(f"  Sparsity: {1 - matrix.nnz / (matrix.shape[0] * matrix.shape[1]):.2%}")


def write_matrix_market_vector(filename, vector):
    """
    Write a dense vector in Matrix Market format (as n x 1 matrix).
    
    Parameters:
    -----------
    filename : str
        Output filename
    vector : ndarray or list
        Vector to write
    """
    vector = np.asarray(vector).flatten()
    
    with open(filename, 'w') as f:
        # Write banner
        f.write("%%MatrixMarket matrix array real general\n")
        
        # Write comments (optional)
        f.write("%% Right-hand side vector\n")
        
        # Write matrix size (n x 1)
        f.write(f"{len(vector)} 1\n")
        
        # Write vector entries
        for v in vector:
            f.write(f"{v:.16f}\n")
    
    print(f"Vector written to {filename}")
    print(f"  Size: {len(vector)}")


def generate_system(n, bandwidth):
    """
    Generate a complete banded lower triangular system Lx = b.
    
    Parameters:
    -----------
    n : int
        System size
    bandwidth : int
        Bandwidth of the matrix
    
    Returns:
    --------
    tuple : (L_matrix, x_vector, b_vector)
        L: sparse lower triangular banded matrix
        x: solution vector
        b: right-hand side vector (b = L*x)
    """
    print(f"\nGenerating {n}x{n} banded lower triangular system with bandwidth {bandwidth}...")
    
    # Generate matrix
    L_coo = generate_banded_lower_triangular_matrix(n, bandwidth)
    
    # Generate solution vector
    x = np.round(np.random.uniform(1, 10, n), PRECISION)
    
    # Compute b = L*x
    L_csr = L_coo.tocsr()
    b = L_csr.dot(x)
    
    print(f"System generated successfully")
    print(f"  ||x|| = {np.linalg.norm(x):.6e}")
    print(f"  ||b|| = {np.linalg.norm(b):.6e}")
    
    return L_coo, x, b


def main():
    parser = argparse.ArgumentParser(
        description='Generate a banded lower triangular linear system in Matrix Market format'
    )
    parser.add_argument('--size', type=int, default=100, 
                        help='Matrix size (default: 1000)')
    parser.add_argument('--bandwidth', type=int, default=10,
                        help='Bandwidth of the banded matrix (default: 10)')
    parser.add_argument('--matrix', type=str, default='matrix.mtx',
                        help='Output matrix filename (default: matrix.mtx)')
    parser.add_argument('--vector', type=str, default='vector.mtx',
                        help='Output vector filename (default: vector.mtx)')
    parser.add_argument('--solution', type=str, default='solution.mtx',
                        help='Output solution filename (default: solution.mtx)')
    
    args = parser.parse_args()
    
    # Generate system
    L, x, b = generate_system(args.size, args.bandwidth)
    
    # Write to files
    print(f"\nWriting output files...")
    write_matrix_market_matrix(args.matrix, L)
    write_matrix_market_vector(args.vector, b)
    write_matrix_market_vector(args.solution, x)
    
    print(f"\nDone! Generated files:")
    print(f"  - {args.matrix} (matrix L)")
    print(f"  - {args.vector} (vector b)")
    print(f"  - {args.solution} (vector x)")


if __name__ == '__main__':
    main()
