#!/usr/bin/env python3
"""
Plot and compare BBTS experiment results from JSON files.
Creates matplotlib visualizations comparing algorithm performance across matrix sizes.
"""

import os
import sys
import json
import glob
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from pathlib import Path
from collections import defaultdict


class ResultsAnalyzer:
    """Analyze and plot experiment results"""
    
    def __init__(self):
        self.all_results = {}
        self.parsed_data = defaultdict(lambda: defaultdict(dict))
    
    def load_json_file(self, filepath):
        """Load a single JSON results file"""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            return data
        except Exception as e:
            print(f"ERROR: Failed to load {filepath}: {e}")
            return None
    
    def load_results(self, file_paths):
        """
        Load multiple results files
        
        Parameters:
        -----------
        file_paths : list or str
            List of file paths or single file path to load
        """
        if isinstance(file_paths, str):
            file_paths = [file_paths]
        
        for filepath in file_paths:
            if not os.path.exists(filepath):
                print(f"WARNING: File not found: {filepath}")
                continue
            
            data = self.load_json_file(filepath)
            if data:
                self.all_results[filepath] = data
                print(f"✓ Loaded: {filepath}")
    
    def parse_results(self):
        """Parse loaded JSON files and extract timing data"""
        
        for filepath, results in self.all_results.items():
            try:
                config = results.get('config', {})
                experiments = results.get('experiments', {})
                
                for size_key, size_data in experiments.items():
                    matrix_size = size_data.get('matrix_size')
                    algorithms = size_data.get('algorithms', {})
                    
                    for algo_name, algo_data in algorithms.items():
                        statistics = algo_data.get('statistics', {})
                        
                        if statistics:
                            key = (filepath, algo_name, matrix_size)
                            self.parsed_data[algo_name][matrix_size] = {
                                'avg_time': statistics.get('avg_time'),
                                'min_time': statistics.get('min_time'),
                                'max_time': statistics.get('max_time'),
                                'std_time': statistics.get('std_time'),
                                'median_time': statistics.get('median_time'),
                                'successful_runs': statistics.get('successful_runs'),
                            }
            
            except Exception as e:
                print(f"ERROR: Failed to parse {filepath}: {e}")
    
    def plot_comparison(self, output_file=None, use_median=False, error_bars=True):
        """
        Plot comparison of algorithms across matrix sizes
        
        Parameters:
        -----------
        output_file : str
            Output file path for saving the plot (optional)
        use_median : bool
            Use median instead of average time
        error_bars : bool
            Show error bars (std dev)
        """
        if not self.parsed_data:
            print("ERROR: No data to plot. Load results first.")
            return
        
        fig, ax = plt.subplots(figsize=(12, 7))
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(self.parsed_data)))
        
        for idx, (algorithm, size_data) in enumerate(sorted(self.parsed_data.items())):
            sizes = sorted(size_data.keys())
            
            if use_median:
                times = [size_data[size]['median_time'] for size in sizes]
                label_suffix = " (Median)"
            else:
                times = [size_data[size]['avg_time'] for size in sizes]
                label_suffix = " (Avg)"
            
            if error_bars:
                stds = [size_data[size]['std_time'] for size in sizes]
                ax.errorbar(sizes, times, yerr=stds, marker='o', label=algorithm + label_suffix,
                           color=colors[idx], linewidth=2, markersize=8, capsize=5, capthick=2)
            else:
                ax.plot(sizes, times, marker='o', label=algorithm + label_suffix,
                       color=colors[idx], linewidth=2, markersize=8)
        
        ax.set_xlabel('Matrix Size', fontsize=12, fontweight='bold')
        ax.set_ylabel('Execution Time (seconds)', fontsize=12, fontweight='bold')
        ax.set_title('BBTS Algorithm Performance Comparison', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10, loc='best')
        
        # Format x-axis to show matrix sizes
        ax.set_xscale('log')
        ax.set_yscale('log')
        
        plt.tight_layout()
        
        if output_file:
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved to: {output_file}")
        else:
            plt.savefig('bbts_comparison.png', dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved to: bbts_comparison.png")
        
    def plot_individual_algorithms(self, output_dir=None):
        """
        Create individual plots for each algorithm
        
        Parameters:
        -----------
        output_dir : str
            Directory to save individual plots
        """
        if not self.parsed_data:
            print("ERROR: No data to plot. Load results first.")
            return
        
        if output_dir is None:
            output_dir = 'plots'
        
        os.makedirs(output_dir, exist_ok=True)
        
        for algorithm, size_data in self.parsed_data.items():
            fig, ax = plt.subplots(figsize=(10, 6))
            
            sizes = sorted(size_data.keys())
            avg_times = [size_data[size]['avg_time'] for size in sizes]
            stds = [size_data[size]['std_time'] for size in sizes]
            
            ax.errorbar(sizes, avg_times, yerr=stds, marker='o', 
                       color='steelblue', linewidth=2, markersize=8, 
                       capsize=5, capthick=2, label='Average ± Std Dev')
            
            ax.set_xlabel('Matrix Size', fontsize=12, fontweight='bold')
            ax.set_ylabel('Execution Time (seconds)', fontsize=12, fontweight='bold')
            ax.set_title(f'{algorithm} Performance Across Matrix Sizes', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=10)
            
            ax.set_xscale('log')
            ax.set_yscale('log')
            
            plt.tight_layout()
            
            output_file = os.path.join(output_dir, f'{algorithm}_performance.png')
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {output_file}")
            
            plt.close()
    
    def plot_speedup(self, baseline_algorithm=None, output_file=None):
        """
        Plot speedup relative to a baseline algorithm
        
        Parameters:
        -----------
        baseline_algorithm : str
            Algorithm to use as baseline (if None, uses first algorithm)
        output_file : str
            Output file path for saving the plot
        """
        if not self.parsed_data:
            print("ERROR: No data to plot. Load results first.")
            return
        
        algorithms = sorted(self.parsed_data.keys())
        
        if baseline_algorithm is None:
            baseline_algorithm = algorithms[0]
        
        if baseline_algorithm not in self.parsed_data:
            print(f"ERROR: Baseline algorithm '{baseline_algorithm}' not found in results")
            return
        
        fig, ax = plt.subplots(figsize=(12, 7))
        
        baseline_data = self.parsed_data[baseline_algorithm]
        colors = plt.cm.tab10(np.linspace(0, 1, len(algorithms)))
        
        for idx, algorithm in enumerate(algorithms):
            algo_data = self.parsed_data[algorithm]
            sizes = sorted(algo_data.keys())
            
            speedups = []
            for size in sizes:
                baseline_time = baseline_data[size]['avg_time']
                algo_time = algo_data[size]['avg_time']
                speedup = baseline_time / algo_time
                speedups.append(speedup)
            
            label = algorithm if algorithm != baseline_algorithm else f"{algorithm} (Baseline)"
            ax.plot(sizes, speedups, marker='o', label=label,
                   color=colors[idx], linewidth=2, markersize=8)
        
        # Add reference line at speedup = 1
        min_size = min([min(self.parsed_data[algo].keys()) for algo in algorithms])
        max_size = max([max(self.parsed_data[algo].keys()) for algo in algorithms])
        ax.axhline(y=1, color='red', linestyle='--', linewidth=1, alpha=0.7, label='1x (Baseline)')
        
        ax.set_xlabel('Matrix Size', fontsize=12, fontweight='bold')
        ax.set_ylabel('Speedup Relative to Baseline', fontsize=12, fontweight='bold')
        ax.set_title(f'Speedup Relative to {baseline_algorithm}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10, loc='best')
        
        ax.set_xscale('log')
        
        plt.tight_layout()
        
        if output_file:
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"✓ Speedup plot saved to: {output_file}")
        else:
            plt.savefig('bbts_speedup.png', dpi=300, bbox_inches='tight')
            print(f"✓ Speedup plot saved to: bbts_speedup.png")
        
    def print_summary(self):
        """Print a text summary of the results"""
        
        if not self.parsed_data:
            print("No data to summarize")
            return
        
        print("\n" + "=" * 80)
        print("  RESULTS SUMMARY")
        print("=" * 80)
        
        for algorithm, size_data in sorted(self.parsed_data.items()):
            print(f"\n{algorithm}:")
            print(f"  Matrix Sizes Tested: {sorted(size_data.keys())}")
            
            for size in sorted(size_data.keys()):
                stats = size_data[size]
                print(f"\n  Size {size}x{size}:")
                print(f"    Min:    {stats['min_time']:.6f}s")
                print(f"    Max:    {stats['max_time']:.6f}s")
                print(f"    Avg:    {stats['avg_time']:.6f}s")
                print(f"    Median: {stats['median_time']:.6f}s")
                print(f"    Stdev:  {stats['std_time']:.6f}s")
                print(f"    Runs:   {stats['successful_runs']}")


def find_results_files(directory=None, pattern=None):
    """
    Find experiment results JSON files
    
    Parameters:
    -----------
    directory : str
        Directory to search (default: experiment_results)
    pattern : str
        Glob pattern (default: results_*.json)
    
    Returns:
    --------
    list : List of file paths
    """
    if directory is None:
        directory = 'experiment_results'
    
    if pattern is None:
        pattern = 'results_*.json'
    
    search_path = os.path.join(directory, pattern)
    files = sorted(glob.glob(search_path))
    
    return files


def main():
    parser = argparse.ArgumentParser(
        description='Plot and compare BBTS experiment results'
    )
    parser.add_argument('-f', '--files', nargs='+',
                        help='Specific JSON files to plot')
    parser.add_argument('-d', '--directory', default='experiment_results',
                        help='Directory containing results files (default: experiment_results)')
    parser.add_argument('--pattern', default='results_*.json',
                        help='Glob pattern for results files (default: results_*.json)')
    parser.add_argument('--median', action='store_true',
                        help='Use median time instead of average')
    parser.add_argument('--no-error-bars', action='store_true',
                        help='Do not show error bars')
    parser.add_argument('--individual', action='store_true',
                        help='Create individual plots for each algorithm')
    parser.add_argument('--speedup', action='store_true',
                        help='Create speedup comparison plot')
    parser.add_argument('--baseline', type=str,
                        help='Baseline algorithm for speedup comparison')
    parser.add_argument('--output', type=str,
                        help='Output file for main comparison plot')
    parser.add_argument('--summary', action='store_true',
                        help='Print text summary')
    
    args = parser.parse_args()
    
    # Determine which files to load
    if args.files:
        files_to_load = args.files
    else:
        files_to_load = find_results_files(args.directory, args.pattern)
        if not files_to_load:
            print(f"ERROR: No results files found in {args.directory}")
            print(f"       Looking for pattern: {args.pattern}")
            sys.exit(1)
    
    print(f"Found {len(files_to_load)} results file(s)")
    
    # Load and analyze results
    analyzer = ResultsAnalyzer()
    analyzer.load_results(files_to_load)
    analyzer.parse_results()
    
    # Print summary if requested
    if args.summary:
        analyzer.print_summary()
    
    # Create plots
    print("\n" + "=" * 80)
    print("  GENERATING PLOTS")
    print("=" * 80)
    
    # Main comparison plot
    print("\nCreating main comparison plot...")
    analyzer.plot_comparison(
        output_file=args.output,
        use_median=args.median,
        error_bars=not args.no_error_bars
    )
    
    # Individual algorithm plots
    if args.individual:
        print("\nCreating individual algorithm plots...")
        analyzer.plot_individual_algorithms()
    
    # Speedup plot
    if args.speedup:
        print("\nCreating speedup comparison plot...")
        analyzer.plot_speedup(baseline_algorithm=args.baseline)
    
    print("\n" + "=" * 80)
    print("  DONE")
    print("=" * 80)


if __name__ == '__main__':
    main()
