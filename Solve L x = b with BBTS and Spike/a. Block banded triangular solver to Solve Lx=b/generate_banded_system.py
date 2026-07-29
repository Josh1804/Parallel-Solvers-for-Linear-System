#!/usr/bin/env python3
"""Generate a banded unit lower triangular linear system with small condition number.
This script creates:
    1. A sparse banded unit lower triangular matrix (L) in Matrix Market format
    2. A right-hand side vector (b) in Matrix Market format
    3. The solution vector (x) for reference

The matrix is well-conditioned by using small sub-diagonal elements to ensure
a small condition number, making the system numerically stable.

Usage:
    python3 generate_banded_system.py [options]
    
Options:
    --size N           Matrix size (default: 128)
    --bandwidth BW     Bandwidth of the banded matrix (default: 2)
    --coeff-scale S    Scale for sub-diagonal coefficients (default: 0.5)
    --matrix FILE      Output matrix filename (default: matrix.mtx)
    --vector FILE      Output vector filename (default: vector.mtx)
    --solution FILE    Output solution filename (default: solution.mtx)
"""

import argparse
import random
import numpy as np
from scipy.sparse import lil_matrix, coo_matrix

PRECISION = 16

def generate_banded_lower_triangular_matrix(n, bandwidth, coeff_scale=0.5, sparsity=0.7, seed=43):
    """
    Generate a unit banded lower triangular matrix with small condition number.
    
    Parameters:
    -----------
    n : int
        Matrix size (n x n)
    bandwidth : int
        Bandwidth (number of diagonals to include below the main diagonal)
    coeff_scale : float
        Scale factor for sub-diagonal coefficients (default: 0.5)
        Smaller values ensure better conditioning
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
        # Diagonal element (always included) - unit triangular
        matrix[i, i] = 1.0
        
        # Lower triangular elements within bandwidth
        # Use small values to ensure well-conditioning
        start_col = max(0, i - bandwidth)
        for j in range(start_col, i):
            if random.random() < sparsity:  # 70% sparsity
                # Scale coefficients to keep condition number small
                matrix[i, j] = round(random.uniform(-coeff_scale, coeff_scale), PRECISION)

    # Check condition number
    cond = np.linalg.cond(matrix.toarray())
    print(f"\nMatrix properties:")
    print(f"  Condition number: {cond:.6e}")
    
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


def generate_system(n, bandwidth, coeff_scale=0.5, sparsity=0.7):
    """
    Generate a complete banded unit lower triangular system Lx = b.
    
    Parameters:
    -----------
    n : int
        System size
    bandwidth : int
        Bandwidth of the matrix
    coeff_scale : float
        Scale factor for sub-diagonal coefficients
    
    Returns:
    --------
    tuple : (L_matrix, x_vector, b_vector)
        L: sparse unit lower triangular banded matrix
        x: solution vector
        b: right-hand side vector (b = L*x)
    """
    print(f"\nGenerating {n}x{n} banded unit lower triangular system")
    print(f"  Bandwidth: {bandwidth}")
    print(f"  Coefficient scale: {coeff_scale}")
    print(f"  Band Sparsity: {sparsity}")
    
    # Generate matrix
    L_coo = generate_banded_lower_triangular_matrix(n, bandwidth, coeff_scale, sparsity)
    
    # Generate solution vector
    x = np.round(np.random.uniform(-10, 10, n), PRECISION)
    
    # Compute b = L*x
    L_csr = L_coo.tocsr()
    b = L_csr.dot(x)
    
    print(f"System generated successfully")
    print(f"  ||x|| = {np.linalg.norm(x):.6e}")
    print(f"  ||b|| = {np.linalg.norm(b):.6e}")
    
    return L_coo, x, b


def main():
    parser = argparse.ArgumentParser(
        description='Generate a banded unit lower triangular system with small condition number'
    )
    parser.add_argument('--size', type=int, default=8192, 
                        help='Matrix size (default: 8192)')
    parser.add_argument('--bandwidth', type=int, default=64,
                        help='Bandwidth of the banded matrix (default: 64)')
    parser.add_argument('--coeff-scale', type=float, default=0.1,
                        help='Scale factor for sub-diagonal coefficients (default: 0.1). '
                             'Smaller values ensure better conditioning.')
    parser.add_argument('--sparsity', type=float, default=0.7,
                        help='Sparsity of the banded section of the matrix (default: 0.7)')
    parser.add_argument('--matrix', type=str, default='matrix.mtx',
                        help='Output matrix filename (default: matrix.mtx)')
    parser.add_argument('--vector', type=str, default='vector.mtx',
                        help='Output vector filename (default: vector.mtx)')
    parser.add_argument('--solution', type=str, default='solution.mtx',
                        help='Output solution filename (default: solution.mtx)')
    
    args = parser.parse_args()
    
    # Generate system
    L, x, b = generate_system(args.size, args.bandwidth, args.coeff_scale, args.sparsity)
    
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
