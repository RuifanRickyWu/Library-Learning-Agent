"""Main runner for executing 1D ARC benchmark tasks."""

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List
import yaml

from agent.openai_agent import OpenAIAgent
from agent.gemini_agent import GeminiAgent
from benchmark_evaluator.dataloader import ARCDataLoader, compare_outputs


class BenchmarkRunner:
    
    def __init__(self, config_path: str = "config.yaml"):
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize agent based on config selection
        agent_type = self.config.get('agent', 'openai')
        
        if agent_type == 'gemini':
            self.agent = GeminiAgent(
                api_key=self.config['gemini']['api_key'],
                model=self.config['gemini']['model'],
                temperature=self.config['gemini']['temperature'],
                max_tokens=self.config['gemini']['max_tokens']
            )
            print(f"Using Gemini agent with model: {self.config['gemini']['model']}")
        else:
            self.agent = OpenAIAgent(
                api_key=self.config['openai']['api_key'],
                model=self.config['openai']['model'],
                temperature=self.config['openai']['temperature'],
                max_tokens=self.config['openai']['max_tokens']
            )
            print(f"Using OpenAI agent with model: {self.config['openai']['model']}")
        
        # Initialize dataloader
        self.dataloader = ARCDataLoader(self.config['paths']['data_dir'])
        
        # Setup results directory
        self.results_dir = Path(self.config['paths']['results_dir'])
        self.results_dir.mkdir(parents=True, exist_ok=True)
    
    def run_single_task(self, task: Dict[str, Any]) -> Dict[str, Any]:

        start_time = time.time()

        train_examples = task['train']
        test_case = task['test'][0]
        test_input = test_case['input']
        test_output_expected = test_case['output']

        result = self.agent.solve_task(train_examples, test_input)
        
        # Compare outputs
        comparison = compare_outputs(result['prediction'], test_output_expected)

        task_result = {
            'task_name': task['task_name'],
            'task_type': task['task_type'],
            'uuid': task.get('uuid'),
            'file_path': task['file_path'],
            'timestamp': datetime.now().isoformat(),
            'runtime_seconds': time.time() - start_time,

            'train_examples': train_examples,
            'test_input': test_input,
            'test_output_expected': test_output_expected,
            'test_output_predicted': result['prediction'],

            'reasoning_path': {
                'prompt_sent': result['prompt'],
                'full_reasoning': result['reasoning'],
                'model_used': result['model'],
                'success': result['success'],
                'error': result['error'],
                'reasoning_length_chars': len(result['reasoning']) if result['reasoning'] else 0,
                'reasoning_length_words': len(result['reasoning'].split()) if result['reasoning'] else 0
            },

            'result': {
                'correct': comparison['correct'],
                'exact_match': comparison['exact_match'],
                'element_accuracy': comparison.get('element_accuracy', 0.0),
                'comparison_error': comparison.get('error'),
                'predicted_output': result['prediction'],
                'expected_output': test_output_expected
            },

            'api_usage': result['usage'],

            'agent_success': result['success'],
            'agent_reasoning': result['reasoning'],
            'agent_error': result['error'],
            'correct': comparison['correct'],
            'exact_match': comparison['exact_match'],
            'element_accuracy': comparison.get('element_accuracy', 0.0),
            'comparison_error': comparison.get('error'),
            'model': result['model'],
            'usage': result['usage'],
            'prompt': result['prompt']
        }
        
        return task_result
    
    def save_individual_reasoning_trace(self, task_result: Dict[str, Any]):
        traces_dir = self.results_dir / "reasoning_traces" / task_result['task_type']
        traces_dir.mkdir(parents=True, exist_ok=True)

        trace_file = traces_dir / f"{task_result['task_name']}_trace.json"

        text_file = traces_dir / f"{task_result['task_name']}_trace.txt"

        with open(trace_file, 'w') as f:
            json.dump(task_result, f, indent=2)

        with open(text_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write(f"TASK: {task_result['task_name']}\n")
            f.write("="*80 + "\n\n")
            
            f.write("TASK TYPE: " + task_result['task_type'] + "\n")
            f.write("TIMESTAMP: " + task_result['timestamp'] + "\n")
            f.write("RUNTIME: {:.2f} seconds\n".format(task_result['runtime_seconds']))
            f.write("MODEL: " + task_result['model'] + "\n\n")
            
            f.write("="*80 + "\n")
            f.write("TRAINING EXAMPLES\n")
            f.write("="*80 + "\n")
            for i, example in enumerate(task_result['train_examples'], 1):
                f.write(f"\nExample {i}:\n")
                f.write(f"  Input:  {example['input'][0]}\n")
                f.write(f"  Output: {example['output'][0]}\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("TEST CASE\n")
            f.write("="*80 + "\n")
            f.write(f"Input:    {task_result['test_input'][0]}\n")
            f.write(f"Expected: {task_result['test_output_expected'][0]}\n")
            if task_result['test_output_predicted']:
                f.write(f"Predicted: {task_result['test_output_predicted'][0]}\n")
            f.write("\n")
            
            f.write("="*80 + "\n")
            f.write("LLM REASONING PATH (Chain-of-Thought)\n")
            f.write("="*80 + "\n\n")
            
            if task_result['reasoning_path']['full_reasoning']:
                f.write(task_result['reasoning_path']['full_reasoning'])
            else:
                f.write("No reasoning available.\n")
            
            f.write("\n\n" + "="*80 + "\n")
            f.write("RESULT\n")
            f.write("="*80 + "\n")
            f.write(f"Correct: {task_result['result']['correct']}\n")
            f.write(f"Exact Match: {task_result['result']['exact_match']}\n")
            f.write(f"Element Accuracy: {task_result['result']['element_accuracy']:.2%}\n")
            
            if task_result['result']['comparison_error']:
                f.write(f"Error: {task_result['result']['comparison_error']}\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("API USAGE\n")
            f.write("="*80 + "\n")
            if task_result['api_usage']:
                f.write(f"Prompt Tokens: {task_result['api_usage']['prompt_tokens']}\n")
                f.write(f"Completion Tokens: {task_result['api_usage']['completion_tokens']}\n")
                f.write(f"Total Tokens: {task_result['api_usage']['total_tokens']}\n")
            else:
                f.write("No usage data available.\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write(f"Reasoning Length: {task_result['reasoning_path']['reasoning_length_words']} words "
                   f"({task_result['reasoning_path']['reasoning_length_chars']} characters)\n")
            f.write("="*80 + "\n")
    
    def run_task_type(self, task_type: str, limit: int = None) -> List[Dict[str, Any]]:
        print(f"\n{'='*60}")
        print(f"Running task type: {task_type}")
        print(f"{'='*60}")

        tasks = self.dataloader.load_task_type(task_type)
        if limit:
            tasks = tasks[:limit]
        
        print(f"Total tasks to run: {len(tasks)}")

        results = []
        for i, task in enumerate(tasks, 1):
            print(f"\n[{i}/{len(tasks)}] Running {task['task_name']}...")
            
            try:
                result = self.run_single_task(task)
                results.append(result)

                self.save_individual_reasoning_trace(result)

                status = "✓ CORRECT" if result['correct'] else "✗ INCORRECT"
                print(f"  Result: {status}")
                print(f"  Reasoning length: {result['reasoning_path']['reasoning_length_words']} words")
                if not result['agent_success']:
                    print(f"  Error: {result['agent_error']}")
                
            except Exception as e:
                print(f"  Failed with exception: {e}")
                results.append({
                    'task_name': task['task_name'],
                    'task_type': task_type,
                    'error': str(e),
                    'correct': False
                })

        num_correct = sum(1 for r in results if r.get('correct', False))
        accuracy = num_correct / len(results) if results else 0.0
        
        print(f"\n{'='*60}")
        print(f"Task Type: {task_type}")
        print(f"Accuracy: {num_correct}/{len(results)} = {accuracy:.2%}")
        print(f"{'='*60}\n")
        
        return results
    
    def run_all_tasks(self, limit_per_type: int = None) -> Dict[str, List[Dict[str, Any]]]:

        all_tasks = self.dataloader.load_all_tasks()
        all_results = {}
        
        for task_type in sorted(all_tasks.keys()):
            results = self.run_task_type(task_type, limit=limit_per_type)
            all_results[task_type] = results

            self.save_results(task_type, results)

        self.save_combined_results(all_results)
        
        return all_results
    
    def save_results(self, task_type: str, results: List[Dict[str, Any]]):

        output_file = self.results_dir / f"{task_type}_results.json"
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Saved results to: {output_file}")

        self.save_reasoning_summary(task_type, results)
    
    def save_reasoning_summary(self, task_type: str, results: List[Dict[str, Any]]):

        summary_file = self.results_dir / f"{task_type}_reasoning_summary.txt"
        
        with open(summary_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write(f"REASONING PATH SUMMARY - {task_type}\n")
            f.write("="*80 + "\n\n")
            
            f.write(f"Total Tasks: {len(results)}\n")

            correct_count = sum(1 for r in results if r.get('correct', False))
            avg_reasoning_length = sum(r['reasoning_path']['reasoning_length_words'] 
                                      for r in results if 'reasoning_path' in r) / len(results)
            total_tokens = sum(r['api_usage']['total_tokens'] 
                             for r in results if r.get('api_usage') and r['api_usage'])
            
            f.write(f"Correct: {correct_count} ({correct_count/len(results):.1%})\n")
            f.write(f"Average Reasoning Length: {avg_reasoning_length:.0f} words\n")
            f.write(f"Total Tokens Used: {total_tokens:,}\n\n")
            
            f.write("="*80 + "\n")
            f.write("INDIVIDUAL TASK SUMMARIES\n")
            f.write("="*80 + "\n\n")
            
            for i, result in enumerate(results, 1):
                status = "✓" if result.get('correct', False) else "✗"
                f.write(f"{i}. {status} {result['task_name']}\n")
                
                if 'reasoning_path' in result:
                    f.write(f"   Runtime: {result['runtime_seconds']:.2f}s | ")
                    f.write(f"Reasoning: {result['reasoning_path']['reasoning_length_words']} words | ")
                    
                    if result.get('api_usage'):
                        f.write(f"Tokens: {result['api_usage']['total_tokens']}")
                    f.write("\n")
                    
                    if not result.get('correct', False):
                        f.write(f"   Error: {result['result'].get('comparison_error', 'Prediction mismatch')}\n")
                
                f.write("\n")
            
            f.write("="*80 + "\n")
            f.write(f"Detailed reasoning traces saved to: result/runtime_result/reasoning_traces/{task_type}/\n")
            f.write("="*80 + "\n")
        
        print(f"Saved reasoning summary to: {summary_file}")
    
    def save_combined_results(self, all_results: Dict[str, List[Dict[str, Any]]]):
        """
        Save combined results from all task types.
        
        Args:
            all_results: Dictionary of all results
        """
        # Create summary with reasoning statistics
        agent_type = self.config.get('agent', 'openai')
        model_name = self.config[agent_type]['model']
        
        summary = {
            'timestamp': datetime.now().isoformat(),
            'agent': agent_type,
            'model': model_name,
            'task_types': {},
            'overall': {},
            'reasoning_statistics': {}
        }
        
        total_tasks = 0
        total_correct = 0
        total_reasoning_words = 0
        total_tokens = 0
        total_runtime = 0
        
        for task_type, results in all_results.items():
            num_tasks = len(results)
            num_correct = sum(1 for r in results if r.get('correct', False))
            accuracy = num_correct / num_tasks if num_tasks > 0 else 0.0
            
            # Calculate reasoning statistics for this task type
            reasoning_words = [r['reasoning_path']['reasoning_length_words'] 
                             for r in results if 'reasoning_path' in r]
            tokens = [r['api_usage']['total_tokens'] 
                     for r in results if r.get('api_usage') and r['api_usage']]
            runtimes = [r['runtime_seconds'] for r in results if 'runtime_seconds' in r]
            
            summary['task_types'][task_type] = {
                'num_tasks': num_tasks,
                'num_correct': num_correct,
                'accuracy': accuracy,
                'avg_reasoning_words': sum(reasoning_words) / len(reasoning_words) if reasoning_words else 0,
                'total_tokens': sum(tokens) if tokens else 0,
                'avg_runtime': sum(runtimes) / len(runtimes) if runtimes else 0
            }
            
            total_tasks += num_tasks
            total_correct += num_correct
            total_reasoning_words += sum(reasoning_words) if reasoning_words else 0
            total_tokens += sum(tokens) if tokens else 0
            total_runtime += sum(runtimes) if runtimes else 0
        
        summary['overall'] = {
            'total_tasks': total_tasks,
            'total_correct': total_correct,
            'overall_accuracy': total_correct / total_tasks if total_tasks > 0 else 0.0,
            'total_runtime_seconds': total_runtime,
            'avg_runtime_per_task': total_runtime / total_tasks if total_tasks > 0 else 0.0
        }
        
        summary['reasoning_statistics'] = {
            'total_reasoning_words': total_reasoning_words,
            'avg_reasoning_words_per_task': total_reasoning_words / total_tasks if total_tasks > 0 else 0.0,
            'total_tokens_used': total_tokens,
            'avg_tokens_per_task': total_tokens / total_tasks if total_tasks > 0 else 0.0
        }
        
        # Save summary
        summary_file = self.results_dir / "summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\nSaved summary to: {summary_file}")
        
        # Print overall summary
        print(f"\n{'='*60}")
        print("OVERALL SUMMARY")
        print(f"{'='*60}")
        print(f"Total Tasks: {total_tasks}")
        print(f"Total Correct: {total_correct}")
        print(f"Overall Accuracy: {summary['overall']['overall_accuracy']:.2%}")
        print(f"Total Runtime: {total_runtime:.1f}s")
        print(f"Total Tokens: {total_tokens:,}")
        print(f"Avg Reasoning Length: {summary['reasoning_statistics']['avg_reasoning_words_per_task']:.0f} words")
        print(f"{'='*60}\n")
        
        # Save detailed reasoning summary
        self.save_overall_reasoning_summary(all_results, summary)
    
    def save_overall_reasoning_summary(self, all_results: Dict[str, List[Dict[str, Any]]], 
                                      summary: Dict[str, Any]):
        """
        Save an overall reasoning summary across all task types.
        
        Args:
            all_results: Dictionary of all results
            summary: Summary statistics dictionary
        """
        summary_file = self.results_dir / "overall_reasoning_summary.txt"
        
        with open(summary_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write("OVERALL REASONING PATH ANALYSIS\n")
            f.write("="*80 + "\n\n")
            
            f.write(f"Timestamp: {summary['timestamp']}\n")
            f.write(f"Model: {summary['model']}\n\n")
            
            f.write("="*80 + "\n")
            f.write("OVERALL STATISTICS\n")
            f.write("="*80 + "\n")
            f.write(f"Total Tasks: {summary['overall']['total_tasks']}\n")
            f.write(f"Total Correct: {summary['overall']['total_correct']}\n")
            f.write(f"Overall Accuracy: {summary['overall']['overall_accuracy']:.2%}\n")
            f.write(f"Total Runtime: {summary['overall']['total_runtime_seconds']:.1f} seconds\n")
            f.write(f"Average Runtime per Task: {summary['overall']['avg_runtime_per_task']:.2f} seconds\n\n")
            
            f.write("="*80 + "\n")
            f.write("REASONING STATISTICS\n")
            f.write("="*80 + "\n")
            f.write(f"Total Reasoning Words: {summary['reasoning_statistics']['total_reasoning_words']:,}\n")
            f.write(f"Average Reasoning Words per Task: {summary['reasoning_statistics']['avg_reasoning_words_per_task']:.0f}\n")
            f.write(f"Total Tokens Used: {summary['reasoning_statistics']['total_tokens_used']:,}\n")
            f.write(f"Average Tokens per Task: {summary['reasoning_statistics']['avg_tokens_per_task']:.0f}\n\n")
            
            f.write("="*80 + "\n")
            f.write("BY TASK TYPE\n")
            f.write("="*80 + "\n\n")
            
            for task_type, stats in summary['task_types'].items():
                f.write(f"{task_type}:\n")
                f.write(f"  Tasks: {stats['num_tasks']}\n")
                f.write(f"  Correct: {stats['num_correct']} ({stats['accuracy']:.1%})\n")
                f.write(f"  Avg Reasoning: {stats['avg_reasoning_words']:.0f} words\n")
                f.write(f"  Total Tokens: {stats['total_tokens']:,}\n")
                f.write(f"  Avg Runtime: {stats['avg_runtime']:.2f}s\n")
                f.write("\n")
            
            f.write("="*80 + "\n")
            f.write("DETAILED TRACES LOCATION\n")
            f.write("="*80 + "\n")
            f.write("Individual task reasoning traces (JSON + TXT) saved to:\n")
            for task_type in summary['task_types'].keys():
                f.write(f"  - result/runtime_result/reasoning_traces/{task_type}/\n")
            f.write("\n")
            
            f.write("Per-task-type summaries saved to:\n")
            for task_type in summary['task_types'].keys():
                f.write(f"  - result/runtime_result/{task_type}_reasoning_summary.txt\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("Each individual trace contains:\n")
            f.write("  - Full prompt sent to the LLM\n")
            f.write("  - Complete reasoning path (Chain-of-Thought)\n")
            f.write("  - Training examples used\n")
            f.write("  - Test input and outputs (expected vs predicted)\n")
            f.write("  - API usage statistics\n")
            f.write("  - Result evaluation\n")
            f.write("="*80 + "\n")
        
        print(f"Saved overall reasoning summary to: {summary_file}")


def main():
    runner = BenchmarkRunner()

    print("Starting benchmark evaluation...")
    results = runner.run_all_tasks()
    
    print("\nBenchmark evaluation complete!")


if __name__ == "__main__":
    main()

