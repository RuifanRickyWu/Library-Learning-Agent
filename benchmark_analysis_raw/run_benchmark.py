"""Main script to run the 1D ARC benchmark."""

import sys
import argparse
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from benchmark_evaluator.runner import BenchmarkRunner


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Run 1D ARC benchmark tasks")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)"
    )
    parser.add_argument(
        "--task-type",
        type=str,
        default=None,
        help="Specific task type to run (e.g., '1d_denoising_1c'). If not specified, runs all task types."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of tasks to run per task type"
    )
    
    args = parser.parse_args()
    
    # Initialize runner
    runner = BenchmarkRunner(config_path=args.config)
    
    # Run tasks
    if args.task_type:
        print(f"Running specific task type: {args.task_type}")
        results = runner.run_task_type(args.task_type, limit=args.limit)
        runner.save_results(args.task_type, results)
    else:
        print("Running all task types")
        results = runner.run_all_tasks(limit_per_type=args.limit)
    
    print("\n✓ Benchmark complete!")


if __name__ == "__main__":
    main()

