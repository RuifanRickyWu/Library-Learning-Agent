#!/usr/bin/env python3
"""
Convenience script to run the complete analysis pipeline:
1. Run benchmark tasks
2. Generate numerical analysis
3. Create visualizations
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from benchmark_evaluator.runner import BenchmarkRunner
from analyzer.numerical_analyzer import NumericalAnalyzer
from analyzer.visualizer import ResultVisualizer


def main():
    """Run the complete analysis pipeline."""
    parser = argparse.ArgumentParser(description="Run complete 1D ARC analysis pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--task-type",
        type=str,
        default=None,
        help="Specific task type to run (e.g., '1d_fill'). If not specified, runs all task types."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of tasks per type (useful for testing)"
    )
    parser.add_argument(
        "--skip-benchmark",
        action="store_true",
        help="Skip benchmark execution and only run analysis on existing results"
    )
    
    args = parser.parse_args()
    
    # Step 1: Run benchmark (unless skipped)
    if not args.skip_benchmark:
        print("\n" + "="*80)
        print("STEP 1: Running Benchmark Tasks")
        print("="*80)
        
        runner = BenchmarkRunner(config_path=args.config)
        
        if args.task_type:
            print(f"Running specific task type: {args.task_type}")
            results = runner.run_task_type(args.task_type, limit=args.limit)
            runner.save_results(args.task_type, results)
        else:
            print("Running all task types")
            results = runner.run_all_tasks(limit_per_type=args.limit)
        
        print("\n✓ Benchmark execution complete!")
    else:
        print("\nSkipping benchmark execution, using existing results...")
    
    # Step 2: Numerical analysis
    print("\n" + "="*80)
    print("STEP 2: Generating Numerical Analysis")
    print("="*80)
    
    try:
        analyzer = NumericalAnalyzer()
        analyzer.load_results()
        report = analyzer.generate_report()
        analyzer.save_report(report)
        
        print("\n✓ Numerical analysis complete!")
    except Exception as e:
        print(f"\n✗ Numerical analysis failed: {e}")
        print("This may be because no results exist yet. Run without --skip-benchmark first.")
    
    # Step 3: Create visualizations
    print("\n" + "="*80)
    print("STEP 3: Creating Visualizations")
    print("="*80)
    
    try:
        visualizer = ResultVisualizer()
        visualizer.load_results()
        visualizer.create_all_visualizations()
        
        print("\n✓ Visualizations complete!")
    except Exception as e:
        print(f"\n✗ Visualization failed: {e}")
        print("This may be because no results exist yet. Run without --skip-benchmark first.")
    
    # Summary
    print("\n" + "="*80)
    print("ANALYSIS PIPELINE COMPLETE!")
    print("="*80)
    print("\nResults locations:")
    print("  - Runtime results:     result/runtime_result/")
    print("  - Numerical analysis:  result/numerical_analysis/")
    print("  - Visualizations:      result/visualization/")
    print("\nTo view summary:")
    print("  cat result/numerical_analysis/analysis_summary.txt")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()

