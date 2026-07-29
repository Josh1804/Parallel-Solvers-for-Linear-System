#!/usr/bin/env python3
"""
Hi Joshua,

Nice job on your presentation!

BBTS (banded unit triangular structure with linear recurrence) is a well-scoped topic, and your mathematical explanation was one of the strongest in the class. Reimplementing this in ParlayLib and MPI after working through the textbook math is the right progression. You've got the Python script generating systems, and you're right that condition number matters. Focus next on the scheduler changes and the ParlayLib rewrite, and write a bit more about why you are seeing the trends you observed, such as about how the scheduling choices interact with the recurrence structure.

Cheers,

Quanquan
"""

"""
Run multiple experiments with BBTS algorithm for various matrix sizes.
Generates banded systems, compiles C++ solver, and collects performance metrics.
"""

import os
import sys
import subprocess
import time
import json
import re
import numpy as np
from datetime import datetime
from pathlib import Path


# ============================================================================
# CONFIGURATION - Easily modify these parameters
# ============================================================================

class ExperimentConfig:
    """Configuration for running experiments"""
    
    # Matrix generation parameters
    MATRIX_SIZES = [256, 1024, 4096, 8192, 16384]  # Different matrix sizes to test
    BANDWIDTH = 64                                     # Bandwidth of the banded matrix
    COEFF_SCALE = 0.1                                  # Scale for coefficients
    SPARSITY = 0.8                                     # Sparsity level
    
    # Experiment parameters
    NUM_RUNS = 25                                       # Number of runs per matrix size
    # Algorithm configurations: list of tuples (base_algorithm, threads, chunk_size)
    # base_algorithm can be: 'OMP_BBTS', 'OMP_Dynamic', 'ParLay', 'Non-Parallel'
    ALGORITHM_CONFIGS = [
        # ('OMP_BBTS', 4, 4),
        ('OMP_BBTS', 4, 8),
        # ('OMP_BBTS', 8, 4),
        ('OMP_BBTS', 8, 8),
        # ('OMP_BBTS', 12, 4),
        # ('OMP_BBTS', 12, 8),
        # ('OMP_Dynamic', 4, 4),
        ('OMP_Dynamic', 4, 8),
        # ('OMP_Dynamic', 8, 4),
        ('OMP_Dynamic', 8, 8),
        # ('OMP_Dynamic', 12, 4),
        # ('OMP_Dynamic', 12, 8),
        ('Non-Parallel', None, None), 
        ('ParLay', None, 8),
    ]
    
    # Output settings
    OUTPUT_DIR = 'new_experiment_results'                  # Directory to store results
    VERBOSE = True                                     # Print detailed output


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def print_header(text):
    """Print a formatted header"""
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80)


def print_section(text):
    """Print a formatted section header"""
    print(f"\n--- {text} ---")


def read_matrix_market_vector(filename):
    """Read a vector from Matrix Market format"""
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


def compute_residual(L, b, x_computed):
    """
    Compute the relative residual ||L*x - b|| / ||b||
    
    Parameters:
    -----------
    L : sparse matrix (csr format)
        The coefficient matrix
    b : array
        Right-hand side vector
    x_computed : array
        Computed solution
    
    Returns:
    --------
    float : Relative residual
    """
    residual = np.linalg.norm(L.dot(x_computed) - b)
    norm_b = np.linalg.norm(b)
    return residual / norm_b if norm_b > 0 else residual


def compile_solver(base_algorithm):
    """
    Compile the C++ BBTS solver
    
    Parameters:
    -----------
    base_algorithm : str
        Base algorithm to compile: 'ParLay', 'OMP_BBTS', 'Non-Parallel', or 'OMP_Dynamic'
    
    Returns:
    --------
    bool : True if compilation successful, False otherwise
    str : Path to the compiled executable
    """
    print_section(f"Compiling {base_algorithm}")
    
    compile_commands = {
        'ParLay': 'g++ -fopenmp -g -w ParLayBBTS.cpp mmio.c ParLaymatcomput.cpp -o ./ParLayBBTS',
        'OMP_BBTS': 'g++ -fopenmp -g -w OMP_BBTS.c mmio.c OMPmatcomput.c -o ./OMP_BBTS',
        'Non-Parallel': 'g++ -fopenmp -g -w NonParBBTS.c mmio.c NonParmatcomput.c -o ./NPBBTS', 
        'OMP_Dynamic': 'g++ -fopenmp -g -w OMP_BBTS_Dynamic.c mmio.c OMPmatcomput_Dynamic.c -o ./OMP_BBTS_Dyn'
    }
    
    executable_names = {
        'ParLay': './ParLayBBTS',
        'OMP_BBTS': './OMP_BBTS',
        'Non-Parallel': './NPBBTS',
        'OMP_Dynamic': './OMP_BBTS_Dyn'
    }
    
    if base_algorithm not in compile_commands:
        print(f"ERROR: Unknown algorithm {base_algorithm}")
        return False, None
    
    cmd = compile_commands[base_algorithm]
    print(f"Command: {cmd}")
    
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            print(f"Compilation failed!")
            print(f"STDERR: {result.stderr}")
            return False, None
        
        print(f"✓ Compilation successful")
        return True, executable_names[base_algorithm]
    
    except subprocess.TimeoutExpired:
        print(f"ERROR: Compilation timed out")
        return False, None
    except Exception as e:
        print(f"ERROR: {e}")
        return False, None


def generate_matrix(matrix_size, bandwidth, coeff_scale, sparsity):
    """
    Generate a banded matrix system using Python functions
    
    Parameters:
    -----------
    matrix_size : int
        Size of the matrix
    bandwidth : int
        Bandwidth of the matrix
    coeff_scale : float
        Scale for coefficients
    sparsity : float
        Sparsity level
    """
    matrix_file = f'matrix-{matrix_size}x{matrix_size}-{bandwidth}-{sparsity}.mtx'
    vector_file = f'vector-{matrix_size}x1-{bandwidth}-{sparsity}.mtx'
    solution_file = f'solution-{matrix_size}x1-{bandwidth}-{sparsity}.mtx'
    
    # Check if all required files already exist
    if os.path.isfile(matrix_file) and os.path.isfile(vector_file) and os.path.isfile(solution_file):
        print_section(f"Generating {matrix_size}x{matrix_size} matrix system")
        print(f"Matrix files already exist, skipping generation")
        return True
    
    print_section(f"Generating {matrix_size}x{matrix_size} matrix system")
    
    cmd = (
        f"python3 generate_banded_system.py "
        f"--size {matrix_size} "
        f"--bandwidth {bandwidth} "
        f"--coeff-scale {coeff_scale} "
        f"--sparsity {sparsity} "
        f"--matrix {matrix_file} "
        f"--vector {vector_file} "
        f"--solution {solution_file}"
    )
    
    try:
        print(f"Command: {cmd}")
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=1200)
        if result.returncode != 0:
            print(f"ERROR: Matrix generation failed!")
            print(f"STDERR: {result.stderr}")
            return False
        
        if ExperimentConfig.VERBOSE:
            print(result.stdout)
        
        print(f"✓ Matrix generated successfully")
        return True
    
    except subprocess.TimeoutExpired:
        print(f"ERROR: Matrix generation timed out")
        return False
    except Exception as e:
        print(f"ERROR: {e}")
        return False

def extract_timing_from_output(stdout):
    """
    Extract timing information from C++ program output.
    Looks for common timing patterns like "time: X.XXXXXX" or "Time: X.XXXXXX seconds"
    
    Parameters:
    -----------
    stdout : str
        Standard output from the C++ program
    
    Returns:
    --------
    float or None : Extracted timing in seconds, or None if not found
    """
    if not stdout:
        return None
    
    # Try various regex patterns for timing information
    patterns = [
        r'[Tt]ime[:\s]+(\d+\.?\d*)\s*(?:seconds?|s)?',  # "time: 1.234" or "Time: 1.234 seconds"
        r'[Ee]xecution\s*[Tt]ime[:\s]+(\d+\.?\d*)',       # "Execution time: 1.234"
        r'[Ee]lapsed[:\s]+(\d+\.?\d*)',                   # "Elapsed: 1.234"
        r'(\d+\.?\d*)\s*(?:seconds?|s)\b',                # "1.234 seconds"
    ]
    
    for pattern in patterns:
        match = re.search(pattern, stdout)
        if match:
            try:
                return float(match.group(1))
            except (ValueError, IndexError):
                continue
    
    return None


def run_solver(executable, matrix_file, vector_file, output_file, run_num, threads=None, chunk_size=None):
    """
    Run the BBTS solver and extract execution time from program output
    
    Parameters:
    -----------
    executable : str
        Path to the compiled executable
    matrix_file : str
        Input matrix file
    vector_file : str
        Input vector file
    output_file : str
        Output solution file
    run_num : int
        Run number (for display)
    threads : int, optional
        Number of threads (for OMP algorithms)
    chunk_size : int, optional
        Chunk size (for OMP algorithms)
    
    Returns:
    --------
    dict : Results containing execution time, status, etc.
    """
    result = {
        'run': run_num,
        'time_seconds': None,
        'success': False,
        'error': None,
        'time_source': None
    }
    
    # Build command based on executable type
    if executable in ['./OMP_BBTS', './OMP_BBTS_Dyn']:
        if threads is None or chunk_size is None:
            result['error'] = "threads and chunk_size required for OMP executables"
            return result
        cmd = f"{executable} {matrix_file} {vector_file} {output_file} {ExperimentConfig.BANDWIDTH} {chunk_size} {threads}"
    elif executable == './ParLayBBTS': 
        if chunk_size is None:
            result['error'] = "chunk_size required for ParLay executable"
            return result
        cmd = f"{executable} {matrix_file} {vector_file} {output_file} {ExperimentConfig.BANDWIDTH} {chunk_size}"
    else:
        cmd = f"{executable} {matrix_file} {vector_file} {output_file} {ExperimentConfig.BANDWIDTH}"
    
    try:
        start_time = time.time()
        proc_result = subprocess.run(
            cmd, 
            shell=True, 
            capture_output=True, 
            text=True, 
            timeout=300
        )
        elapsed_time = time.time() - start_time
        
        if proc_result.returncode != 0:
            result['error'] = f"Solver failed with return code {proc_result.returncode}"
            result['stderr'] = proc_result.stderr
        else:
            result['success'] = True
            result['stdout'] = proc_result.stdout
            
            # Try to extract timing from program output first
            extracted_time = extract_timing_from_output(proc_result.stdout)
            
            if extracted_time is not None:
                result['time_seconds'] = extracted_time
                result['time_source'] = 'program_output'
            else:
                # Fall back to measured elapsed time if timing not found in output
                result['time_seconds'] = elapsed_time
                result['time_source'] = 'elapsed_time'
        
    except subprocess.TimeoutExpired:
        result['error'] = "Solver execution timed out (300s)"
    except Exception as e:
        result['error'] = str(e)
    
    return result


def verify_solution(matrix_size, run_num):
    """
    Verify the computed solution by comparing with expected solution
    
    Parameters:
    -----------
    matrix_size : int
        Size of the matrix (for reference)
    run_num : int
        Run number (for display)
    
    Returns:
    --------
    dict : Verification results
    """
    verification = {
        'success': False,
        'relative_residual': None,
        'error': None,
        'solution_norm': None
    }
    
    try:
        # Read files
        from scipy.sparse import coo_matrix
        
        # Read matrix
        with open('matrix.mtx', 'r') as f:
            for line in f:
                if not line.startswith('%'):
                    break
            m, n, nnz = map(int, line.split())
            row, col, data = [], [], []
            for line in f:
                i, j, v = line.split()
                row.append(int(i) - 1)
                col.append(int(j) - 1)
                data.append(float(v))
        L = coo_matrix((data, (row, col)), shape=(m, n)).tocsr()
        
        # Read vectors
        b = read_matrix_market_vector('vector.mtx')
        x_computed = read_matrix_market_vector('x.mtx')
        x_expected = read_matrix_market_vector('solution.mtx')
        
        # Compute metrics
        relative_residual = compute_residual(L, b, x_computed)
        solution_norm = np.linalg.norm(x_computed)
        solution_error = np.linalg.norm(x_computed - x_expected)
        
        verification['success'] = True
        verification['relative_residual'] = relative_residual
        verification['solution_norm'] = solution_norm
        verification['solution_error'] = solution_error
        
    except Exception as e:
        verification['error'] = str(e)
    
    return verification


# ============================================================================
# MAIN EXPERIMENT RUNNER
# ============================================================================

def run_experiments():
    """Main experiment runner"""
    
    print_header(f"BBTS Algorithm Experiments")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Create output directory
    os.makedirs(ExperimentConfig.OUTPUT_DIR, exist_ok=True)
    
    # Initialize results storage
    all_results = {
        'config': {
            'matrix_sizes': ExperimentConfig.MATRIX_SIZES,
            'bandwidth': ExperimentConfig.BANDWIDTH,
            'coeff_scale': ExperimentConfig.COEFF_SCALE,
            'num_runs': ExperimentConfig.NUM_RUNS,
            'algorithm_configs': ExperimentConfig.ALGORITHM_CONFIGS,
            'timestamp': datetime.now().isoformat()
        },
        'experiments': {}
    }
    
    # Compile all unique base algorithms first
    print_header("COMPILATION PHASE")
    compiled_executables = {}
    unique_base_algorithms = set(algo[0] for algo in ExperimentConfig.ALGORITHM_CONFIGS)
    
    for base_algorithm in unique_base_algorithms:
        success, executable = compile_solver(base_algorithm)
        if success:
            compiled_executables[base_algorithm] = executable
        else:
            print(f"ERROR: Failed to compile {base_algorithm}")
            return
    
    if not compiled_executables:
        print("ERROR: No algorithms compiled successfully!")
        return
    
    print(f"\n✓ All algorithms compiled successfully")
    
    # Run experiments for each matrix size
    print_header("EXPERIMENT PHASE")
    
    for matrix_size in ExperimentConfig.MATRIX_SIZES:
        size_key = f"size_{matrix_size}"
        all_results['experiments'][size_key] = {
            'matrix_size': matrix_size,
            'algorithms': {}
        }
        
        print_section(f"Matrix Size: {matrix_size}x{matrix_size}")
        
        # Generate matrix for this size
        if not generate_matrix(
            matrix_size,
            ExperimentConfig.BANDWIDTH,
            ExperimentConfig.COEFF_SCALE,
            ExperimentConfig.SPARSITY
        ):
            print(f"ERROR: Failed to generate matrix for size {matrix_size}")
            continue
        
        # Run each algorithm configuration
        for base_algorithm, threads, chunk_size in ExperimentConfig.ALGORITHM_CONFIGS:
            # Generate algorithm display name
            if base_algorithm == 'OMP_BBTS':
                algo_name = f"OMP Static {threads}T {chunk_size}C"
            elif base_algorithm == 'OMP_Dynamic':
                algo_name = f"OMP Dynamic {threads}T {chunk_size}C"
            elif base_algorithm == 'ParLay':
                algo_name = f"ParLay {chunk_size}C"
            else:
                algo_name = base_algorithm
            
            print_section(f"Algorithm: {algo_name}")
            
            executable = compiled_executables[base_algorithm]
            algo_results = {
                'algorithm': algo_name,
                'base_algorithm': base_algorithm,
                'threads': threads if base_algorithm in ['OMP_BBTS', 'OMP_Dynamic'] else None,
                'chunk_size': chunk_size if base_algorithm in ['OMP_BBTS', 'OMP_Dynamic', 'ParLay'] else None,
                'runs': [],
                'statistics': {}
            }
            
            timings = []
            
            for run_num in range(1, ExperimentConfig.NUM_RUNS + 1):
                print(f"\n  Run {run_num}/{ExperimentConfig.NUM_RUNS}...", end=" ", flush=True)
                
                # Run solver
                solver_result = run_solver(
                    executable,
                    f"matrix-{matrix_size}x{matrix_size}-{ExperimentConfig.BANDWIDTH}-{ExperimentConfig.SPARSITY}.mtx",
                    f"vector-{matrix_size}x1-{ExperimentConfig.BANDWIDTH}-{ExperimentConfig.SPARSITY}.mtx",
                    f"x-{matrix_size}x1-{ExperimentConfig.BANDWIDTH}-{ExperimentConfig.SPARSITY}.mtx",
                    run_num,
                    threads=threads if base_algorithm in ['OMP_BBTS', 'OMP_Dynamic'] else None,
                    chunk_size=chunk_size if base_algorithm in ['OMP_BBTS', 'OMP_Dynamic', 'ParLay'] else None
                )
                
                # Verify solution
                verification = verify_solution(matrix_size, run_num)
                
                # Combine results
                run_result = {
                    'run': run_num,
                    'solver': solver_result,
                    'verification': verification
                }
                
                algo_results['runs'].append(run_result)
                
                if solver_result['success']:
                    timings.append(solver_result['time_seconds'])
                    print(f"✓ {solver_result['time_seconds']:.6f}s", end="")
                    
                    if verification['success']:
                        print(f" | Residual: {verification['relative_residual']:.6e}")
                    else:
                        print(f" | Verification failed: {verification['error']}")
                else:
                    print(f"✗ {solver_result['error']}")
            
            # Compute statistics
            if timings:
                algo_results['statistics'] = {
                    'min_time': min(timings),
                    'max_time': max(timings),
                    'avg_time': np.mean(timings),
                    'std_time': np.std(timings),
                    'median_time': np.median(timings),
                    'successful_runs': len(timings)
                }
                
                print(f"\n  Statistics for {algo_name}:")
                print(f"    Min:    {algo_results['statistics']['min_time']:.6f}s")
                print(f"    Max:    {algo_results['statistics']['max_time']:.6f}s")
                print(f"    Avg:    {algo_results['statistics']['avg_time']:.6f}s")
                print(f"    Median: {algo_results['statistics']['median_time']:.6f}s")
                print(f"    Stdev:  {algo_results['statistics']['std_time']:.6f}s")
            
            all_results['experiments'][size_key]['algorithms'][algo_name] = algo_results
    
    # Save results to JSON
    print_header("SAVING RESULTS")
    results_file = os.path.join(
        ExperimentConfig.OUTPUT_DIR,
        f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"✓ Results saved to: {results_file}")
    
    # Print summary
    print_header("SUMMARY")
    print(f"Total matrix sizes tested: {len(ExperimentConfig.MATRIX_SIZES)}")
    print(f"Total algorithm configurations tested: {len(ExperimentConfig.ALGORITHM_CONFIGS)}")
    print(f"Runs per configuration: {ExperimentConfig.NUM_RUNS}")
    print(f"Total experiment runs: {len(ExperimentConfig.MATRIX_SIZES) * len(ExperimentConfig.ALGORITHM_CONFIGS) * ExperimentConfig.NUM_RUNS}")
    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == '__main__':
    try:
        run_experiments()
    except KeyboardInterrupt:
        print("\n\nExperiments interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nFATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
