"""Numerical analyzer for benchmark results."""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Tuple
from collections import defaultdict


class NumericalAnalyzer:
    """Analyzer for computing statistics and metrics on benchmark results."""
    
    def __init__(self, results_dir: str = "result/runtime_result"):

        self.results_dir = Path(results_dir)
        self.results = {}
        self.summary = None
    
    def load_results(self):
        """Load all result files from the results directory."""
        if not self.results_dir.exists():
            raise ValueError(f"Results directory does not exist: {self.results_dir}")
        
        # Load individual task type results
        for json_file in self.results_dir.glob("*_results.json"):
            task_type = json_file.stem.replace("_results", "")
            with open(json_file, 'r') as f:
                self.results[task_type] = json.load(f)
        
        # Load summary if exists
        summary_file = self.results_dir / "summary.json"
        if summary_file.exists():
            with open(summary_file, 'r') as f:
                self.summary = json.load(f)
        
        print(f"Loaded results for {len(self.results)} task types")
    
    def compute_basic_statistics(self) -> Dict[str, Any]:
        """
        Compute basic statistics across all tasks.
        
        Returns:
            Dictionary containing basic statistics
        """
        stats = {
            'task_types': {},
            'overall': {}
        }
        
        all_correct = []
        all_element_accuracies = []
        all_runtimes = []
        all_token_usage = []
        
        for task_type, results in self.results.items():
            correct = [r.get('correct', False) for r in results]
            element_accs = [r.get('element_accuracy', 0.0) for r in results if r.get('element_accuracy') is not None]
            runtimes = [r.get('runtime_seconds', 0.0) for r in results if r.get('runtime_seconds') is not None]
            
            # Token usage
            token_counts = []
            for r in results:
                usage = r.get('usage')
                if usage and usage.get('total_tokens'):
                    token_counts.append(usage['total_tokens'])
            
            # Compute statistics for this task type
            stats['task_types'][task_type] = {
                'num_tasks': len(results),
                'num_correct': sum(correct),
                'accuracy': np.mean(correct) if correct else 0.0,
                'element_accuracy_mean': np.mean(element_accs) if element_accs else 0.0,
                'element_accuracy_std': np.std(element_accs) if element_accs else 0.0,
                'runtime_mean': np.mean(runtimes) if runtimes else 0.0,
                'runtime_std': np.std(runtimes) if runtimes else 0.0,
                'runtime_median': np.median(runtimes) if runtimes else 0.0,
                'tokens_mean': np.mean(token_counts) if token_counts else 0.0,
                'tokens_std': np.std(token_counts) if token_counts else 0.0,
                'tokens_total': sum(token_counts) if token_counts else 0
            }
            
            # Aggregate for overall stats
            all_correct.extend(correct)
            all_element_accuracies.extend(element_accs)
            all_runtimes.extend(runtimes)
            all_token_usage.extend(token_counts)
        
        # Overall statistics
        stats['overall'] = {
            'total_tasks': len(all_correct),
            'total_correct': sum(all_correct),
            'overall_accuracy': np.mean(all_correct) if all_correct else 0.0,
            'element_accuracy_mean': np.mean(all_element_accuracies) if all_element_accuracies else 0.0,
            'element_accuracy_std': np.std(all_element_accuracies) if all_element_accuracies else 0.0,
            'runtime_mean': np.mean(all_runtimes) if all_runtimes else 0.0,
            'runtime_std': np.std(all_runtimes) if all_runtimes else 0.0,
            'runtime_total': sum(all_runtimes) if all_runtimes else 0.0,
            'tokens_mean': np.mean(all_token_usage) if all_token_usage else 0.0,
            'tokens_total': sum(all_token_usage) if all_token_usage else 0
        }
        
        return stats
    
    def compute_error_analysis(self) -> Dict[str, Any]:
        """
        Analyze errors and failure patterns.
        
        Returns:
            Dictionary containing error analysis
        """
        error_analysis = {
            'by_task_type': {},
            'error_types': defaultdict(int),
            'agent_failures': [],
            'prediction_failures': []
        }
        
        for task_type, results in self.results.items():
            task_errors = {
                'total_errors': 0,
                'agent_errors': 0,
                'prediction_errors': 0,
                'failed_tasks': []
            }
            
            for result in results:
                if not result.get('correct', False):
                    task_errors['total_errors'] += 1
                    
                    # Categorize error type
                    if not result.get('agent_success', True):
                        task_errors['agent_errors'] += 1
                        error_analysis['agent_failures'].append({
                            'task_name': result.get('task_name'),
                            'task_type': task_type,
                            'error': result.get('agent_error')
                        })
                        error_analysis['error_types']['agent_failure'] += 1
                    else:
                        task_errors['prediction_errors'] += 1
                        error_analysis['prediction_failures'].append({
                            'task_name': result.get('task_name'),
                            'task_type': task_type,
                            'expected': result.get('test_output_expected'),
                            'predicted': result.get('test_output_predicted')
                        })
                        error_analysis['error_types']['prediction_error'] += 1
                    
                    task_errors['failed_tasks'].append(result.get('task_name'))
            
            error_analysis['by_task_type'][task_type] = task_errors
        
        return error_analysis
    
    def compute_performance_metrics(self) -> Dict[str, Any]:
        """
        Compute detailed performance metrics.
        
        Returns:
            Dictionary containing performance metrics
        """
        metrics = {
            'by_task_type': {},
            'overall': {}
        }
        
        all_precisions = []
        all_recalls = []
        all_f1s = []
        
        for task_type, results in self.results.items():
            correct_preds = sum(1 for r in results if r.get('correct', False))
            total_preds = len(results)
            successful_preds = sum(1 for r in results if r.get('agent_success', False))
            
            precision = correct_preds / successful_preds if successful_preds > 0 else 0.0
            recall = correct_preds / total_preds if total_preds > 0 else 0.0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            
            metrics['by_task_type'][task_type] = {
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'success_rate': successful_preds / total_preds if total_preds > 0 else 0.0
            }
            
            all_precisions.append(precision)
            all_recalls.append(recall)
            all_f1s.append(f1)
        
        # Compute macro averages
        metrics['overall'] = {
            'macro_precision': np.mean(all_precisions) if all_precisions else 0.0,
            'macro_recall': np.mean(all_recalls) if all_recalls else 0.0,
            'macro_f1': np.mean(all_f1s) if all_f1s else 0.0
        }
        
        return metrics
    
    def generate_report(self) -> Dict[str, Any]:
        """
        Generate a comprehensive numerical analysis report.
        
        Returns:
            Dictionary containing complete analysis
        """
        print("Computing statistics...")
        basic_stats = self.compute_basic_statistics()
        
        print("Analyzing errors...")
        error_analysis = self.compute_error_analysis()
        
        print("Computing performance metrics...")
        performance_metrics = self.compute_performance_metrics()
        
        report = {
            'basic_statistics': basic_stats,
            'error_analysis': error_analysis,
            'performance_metrics': performance_metrics
        }
        
        return report
    
    def save_report(self, report: Dict[str, Any], output_dir: str = "result/numerical_analysis"):
        """
        Save the analysis report to files.
        
        Args:
            report: Analysis report dictionary
            output_dir: Directory to save the report
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save complete report as JSON
        report_file = output_path / "analysis_report.json"
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"Saved analysis report to: {report_file}")
        
        # Save human-readable summary
        self.save_readable_summary(report, output_path / "analysis_summary.txt")
    
    def save_readable_summary(self, report: Dict[str, Any], output_file: Path):
        """
        Save a human-readable summary of the analysis.
        
        Args:
            report: Analysis report dictionary
            output_file: Path to output file
        """
        with open(output_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write("1D ARC BENCHMARK - NUMERICAL ANALYSIS REPORT\n")
            f.write("="*80 + "\n\n")
            
            # Basic Statistics
            f.write("BASIC STATISTICS\n")
            f.write("-"*80 + "\n")
            overall = report['basic_statistics']['overall']
            f.write(f"Total Tasks: {overall['total_tasks']}\n")
            f.write(f"Total Correct: {overall['total_correct']}\n")
            f.write(f"Overall Accuracy: {overall['overall_accuracy']:.2%}\n")
            f.write(f"Element Accuracy: {overall['element_accuracy_mean']:.2%} (±{overall['element_accuracy_std']:.2%})\n")
            f.write(f"Average Runtime: {overall['runtime_mean']:.2f}s (±{overall['runtime_std']:.2f}s)\n")
            f.write(f"Total Runtime: {overall['runtime_total']:.2f}s\n")
            f.write(f"Total Tokens Used: {overall['tokens_total']:,}\n")
            f.write(f"Average Tokens per Task: {overall['tokens_mean']:.0f}\n\n")
            
            # Per Task Type Statistics
            f.write("STATISTICS BY TASK TYPE\n")
            f.write("-"*80 + "\n")
            for task_type, stats in report['basic_statistics']['task_types'].items():
                f.write(f"\n{task_type}:\n")
                f.write(f"  Tasks: {stats['num_tasks']}\n")
                f.write(f"  Correct: {stats['num_correct']}\n")
                f.write(f"  Accuracy: {stats['accuracy']:.2%}\n")
                f.write(f"  Element Accuracy: {stats['element_accuracy_mean']:.2%} (±{stats['element_accuracy_std']:.2%})\n")
                f.write(f"  Avg Runtime: {stats['runtime_mean']:.2f}s\n")
                f.write(f"  Total Tokens: {stats['tokens_total']:,}\n")
            
            # Error Analysis
            f.write("\n\nERROR ANALYSIS\n")
            f.write("-"*80 + "\n")
            error_types = report['error_analysis']['error_types']
            f.write(f"Total Errors: {sum(error_types.values())}\n")
            f.write(f"  Agent Failures: {error_types.get('agent_failure', 0)}\n")
            f.write(f"  Prediction Errors: {error_types.get('prediction_error', 0)}\n\n")
            
            for task_type, errors in report['error_analysis']['by_task_type'].items():
                if errors['total_errors'] > 0:
                    f.write(f"\n{task_type}:\n")
                    f.write(f"  Total Errors: {errors['total_errors']}\n")
                    f.write(f"  Agent Errors: {errors['agent_errors']}\n")
                    f.write(f"  Prediction Errors: {errors['prediction_errors']}\n")
            
            # Performance Metrics
            f.write("\n\nPERFORMANCE METRICS\n")
            f.write("-"*80 + "\n")
            overall_perf = report['performance_metrics']['overall']
            f.write(f"Macro-averaged Performance:\n")
            f.write(f"  Precision: {overall_perf['macro_precision']:.2%}\n")
            f.write(f"  Recall: {overall_perf['macro_recall']:.2%}\n")
            f.write(f"  F1 Score: {overall_perf['macro_f1']:.2%}\n\n")
            
            for task_type, perf in report['performance_metrics']['by_task_type'].items():
                f.write(f"\n{task_type}:\n")
                f.write(f"  Precision: {perf['precision']:.2%}\n")
                f.write(f"  Recall: {perf['recall']:.2%}\n")
                f.write(f"  F1 Score: {perf['f1_score']:.2%}\n")
                f.write(f"  Success Rate: {perf['success_rate']:.2%}\n")
            
            f.write("\n" + "="*80 + "\n")
        
        print(f"Saved readable summary to: {output_file}")


def main():
    """Main entry point for running numerical analysis."""
    analyzer = NumericalAnalyzer()
    
    print("Loading results...")
    analyzer.load_results()
    
    print("Generating analysis report...")
    report = analyzer.generate_report()
    
    print("Saving report...")
    analyzer.save_report(report)
    
    print("\n✓ Numerical analysis complete!")


if __name__ == "__main__":
    main()

