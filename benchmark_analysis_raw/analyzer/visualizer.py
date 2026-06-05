"""Visualizer for creating charts and plots from benchmark results."""

import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
import seaborn as sns


class ResultVisualizer:
    """Create visualizations for benchmark analysis."""
    
    def __init__(self, results_dir: str = "result/runtime_result", output_dir: str = "result/visualization"):
        """
        Initialize the visualizer.
        
        Args:
            results_dir: Directory containing result JSON files
            output_dir: Directory to save visualization files
        """
        self.results_dir = Path(results_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.results = {}
        self.summary = None
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)
    
    def load_results(self):
        """Load all result files."""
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
    
    def plot_accuracy_by_task_type(self):
        """Create bar chart of accuracy by task type."""
        task_types = []
        accuracies = []
        num_tasks = []
        
        for task_type, results in sorted(self.results.items()):
            correct = sum(1 for r in results if r.get('correct', False))
            total = len(results)
            accuracy = correct / total if total > 0 else 0.0
            
            task_types.append(task_type)
            accuracies.append(accuracy)
            num_tasks.append(total)
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        bars = ax.bar(range(len(task_types)), accuracies, color='steelblue', alpha=0.8)
        
        # Color bars based on accuracy
        for i, (bar, acc) in enumerate(zip(bars, accuracies)):
            if acc >= 0.8:
                bar.set_color('green')
            elif acc >= 0.5:
                bar.set_color('orange')
            else:
                bar.set_color('red')
        
        ax.set_xlabel('Task Type', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
        ax.set_title('Accuracy by Task Type', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(task_types)))
        ax.set_xticklabels(task_types, rotation=45, ha='right')
        ax.set_ylim([0, 1.05])
        
        # Add value labels on bars
        for i, (acc, n) in enumerate(zip(accuracies, num_tasks)):
            ax.text(i, acc + 0.02, f'{acc:.1%}\n(n={n})', 
                   ha='center', va='bottom', fontsize=9)
        
        # Add legend
        green_patch = mpatches.Patch(color='green', label='≥80% accuracy')
        orange_patch = mpatches.Patch(color='orange', label='50-80% accuracy')
        red_patch = mpatches.Patch(color='red', label='<50% accuracy')
        ax.legend(handles=[green_patch, orange_patch, red_patch], loc='upper right')
        
        plt.tight_layout()
        output_file = self.output_dir / "accuracy_by_task_type.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {output_file}")
    
    def plot_runtime_distribution(self):
        """Create box plot of runtime distribution by task type."""
        task_types = []
        runtime_data = []
        
        for task_type, results in sorted(self.results.items()):
            runtimes = [r.get('runtime_seconds', 0) for r in results if r.get('runtime_seconds') is not None]
            if runtimes:
                task_types.append(task_type)
                runtime_data.append(runtimes)
        
        if not runtime_data:
            print("No runtime data available")
            return
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        bp = ax.boxplot(runtime_data, labels=task_types, patch_artist=True)
        
        # Color the boxes
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
            patch.set_alpha(0.7)
        
        ax.set_xlabel('Task Type', fontsize=12, fontweight='bold')
        ax.set_ylabel('Runtime (seconds)', fontsize=12, fontweight='bold')
        ax.set_title('Runtime Distribution by Task Type', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        output_file = self.output_dir / "runtime_distribution.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {output_file}")
    
    def plot_token_usage(self):
        """Create visualization of token usage."""
        task_types = []
        avg_tokens = []
        total_tokens = []
        
        for task_type, results in sorted(self.results.items()):
            tokens = []
            for r in results:
                usage = r.get('usage')
                if usage and usage.get('total_tokens'):
                    tokens.append(usage['total_tokens'])
            
            if tokens:
                task_types.append(task_type)
                avg_tokens.append(np.mean(tokens))
                total_tokens.append(sum(tokens))
        
        if not avg_tokens:
            print("No token usage data available")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Average tokens per task
        ax1.bar(range(len(task_types)), avg_tokens, color='coral', alpha=0.8)
        ax1.set_xlabel('Task Type', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Average Tokens per Task', fontsize=12, fontweight='bold')
        ax1.set_title('Average Token Usage per Task', fontsize=14, fontweight='bold')
        ax1.set_xticks(range(len(task_types)))
        ax1.set_xticklabels(task_types, rotation=45, ha='right')
        
        for i, val in enumerate(avg_tokens):
            ax1.text(i, val + max(avg_tokens) * 0.02, f'{val:.0f}', 
                    ha='center', va='bottom', fontsize=9)
        
        # Total tokens by task type
        ax2.bar(range(len(task_types)), total_tokens, color='lightseagreen', alpha=0.8)
        ax2.set_xlabel('Task Type', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Total Tokens', fontsize=12, fontweight='bold')
        ax2.set_title('Total Token Usage by Task Type', fontsize=14, fontweight='bold')
        ax2.set_xticks(range(len(task_types)))
        ax2.set_xticklabels(task_types, rotation=45, ha='right')
        
        for i, val in enumerate(total_tokens):
            ax2.text(i, val + max(total_tokens) * 0.02, f'{val:,}', 
                    ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        output_file = self.output_dir / "token_usage.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {output_file}")
    
    def plot_error_breakdown(self):
        """Create pie chart of error types."""
        agent_errors = 0
        prediction_errors = 0
        correct = 0
        
        for task_type, results in self.results.items():
            for r in results:
                if r.get('correct', False):
                    correct += 1
                elif not r.get('agent_success', True):
                    agent_errors += 1
                else:
                    prediction_errors += 1
        
        total = correct + agent_errors + prediction_errors
        
        if total == 0:
            print("No data available for error breakdown")
            return
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        sizes = [correct, prediction_errors, agent_errors]
        labels = [f'Correct\n({correct})', 
                 f'Prediction Errors\n({prediction_errors})',
                 f'Agent Failures\n({agent_errors})']
        colors = ['#2ecc71', '#e74c3c', '#e67e22']
        explode = (0.05, 0.05, 0.05)
        
        wedges, texts, autotexts = ax.pie(sizes, explode=explode, labels=labels, colors=colors,
                                           autopct='%1.1f%%', shadow=True, startangle=90,
                                           textprops={'fontsize': 12, 'fontweight': 'bold'})
        
        ax.set_title('Overall Results Distribution', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        output_file = self.output_dir / "error_breakdown.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {output_file}")
    
    def plot_success_vs_accuracy(self):
        """Create scatter plot comparing success rate vs accuracy."""
        task_types = []
        success_rates = []
        accuracies = []
        num_tasks_list = []
        
        for task_type, results in sorted(self.results.items()):
            total = len(results)
            correct = sum(1 for r in results if r.get('correct', False))
            successful = sum(1 for r in results if r.get('agent_success', True))
            
            task_types.append(task_type)
            success_rates.append(successful / total if total > 0 else 0.0)
            accuracies.append(correct / total if total > 0 else 0.0)
            num_tasks_list.append(total)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        scatter = ax.scatter(success_rates, accuracies, s=[n*10 for n in num_tasks_list],
                            alpha=0.6, c=range(len(task_types)), cmap='viridis')
        
        # Add labels for each point
        for i, txt in enumerate(task_types):
            ax.annotate(txt, (success_rates[i], accuracies[i]), 
                       fontsize=9, ha='right', alpha=0.7)
        
        # Add diagonal line (perfect correlation)
        ax.plot([0, 1], [0, 1], 'r--', alpha=0.3, label='Perfect correlation')
        
        ax.set_xlabel('Agent Success Rate', fontsize=12, fontweight='bold')
        ax.set_ylabel('Prediction Accuracy', fontsize=12, fontweight='bold')
        ax.set_title('Agent Success Rate vs Prediction Accuracy', fontsize=14, fontweight='bold')
        ax.set_xlim([0, 1.05])
        ax.set_ylim([0, 1.05])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_file = self.output_dir / "success_vs_accuracy.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {output_file}")
    
    def plot_element_accuracy_comparison(self):
        """Create comparison of exact match vs element accuracy."""
        task_types = []
        exact_accuracies = []
        element_accuracies = []
        
        for task_type, results in sorted(self.results.items()):
            exact = [r.get('correct', False) for r in results]
            elements = [r.get('element_accuracy', 0.0) for r in results if r.get('element_accuracy') is not None]
            
            if exact:
                task_types.append(task_type)
                exact_accuracies.append(np.mean(exact))
                element_accuracies.append(np.mean(elements) if elements else 0.0)
        
        if not task_types:
            print("No accuracy data available")
            return
        
        x = np.arange(len(task_types))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        bars1 = ax.bar(x - width/2, exact_accuracies, width, label='Exact Match', 
                      color='steelblue', alpha=0.8)
        bars2 = ax.bar(x + width/2, element_accuracies, width, label='Element Accuracy',
                      color='lightcoral', alpha=0.8)
        
        ax.set_xlabel('Task Type', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
        ax.set_title('Exact Match vs Element-wise Accuracy', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(task_types, rotation=45, ha='right')
        ax.legend()
        ax.set_ylim([0, 1.05])
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.2%}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        output_file = self.output_dir / "accuracy_comparison.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {output_file}")
    
    def create_all_visualizations(self):
        """Create all available visualizations."""
        print("Creating visualizations...")
        
        self.plot_accuracy_by_task_type()
        self.plot_runtime_distribution()
        self.plot_token_usage()
        self.plot_error_breakdown()
        self.plot_success_vs_accuracy()
        self.plot_element_accuracy_comparison()
        
        print(f"\n✓ All visualizations saved to: {self.output_dir}")


def main():
    """Main entry point for creating visualizations."""
    visualizer = ResultVisualizer()
    
    print("Loading results...")
    visualizer.load_results()
    
    print("Creating visualizations...")
    visualizer.create_all_visualizations()
    
    print("\n✓ Visualization complete!")


if __name__ == "__main__":
    main()

