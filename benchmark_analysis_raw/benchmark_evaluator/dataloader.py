"""Dataloader for 1D ARC benchmark tasks."""

import json
import os
from pathlib import Path
from typing import Dict, List, Any, Tuple


class ARCDataLoader:
    """Loader for 1D ARC task datasets."""
    
    def __init__(self, data_dir: str):
        """
        Initialize the dataloader.
        
        Args:
            data_dir: Root directory containing task folders
        """
        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            raise ValueError(f"Data directory does not exist: {data_dir}")
    
    def load_task(self, task_path: str) -> Dict[str, Any]:
        """
        Load a single task from a JSON file.
        
        Args:
            task_path: Path to the task JSON file
            
        Returns:
            Dictionary containing train and test data
        """
        with open(task_path, 'r') as f:
            data = json.load(f)
        
        return {
            'train': data.get('train', []),
            'test': data.get('test', []),
            'uuid': data.get('uuid', None),
            'task_name': Path(task_path).stem,
            'task_type': Path(task_path).parent.name,
            'file_path': str(task_path)
        }
    
    def load_task_type(self, task_type: str) -> List[Dict[str, Any]]:
        """
        Load all tasks of a specific type.
        
        Args:
            task_type: Name of the task type folder (e.g., '1d_denoising_1c')
            
        Returns:
            List of task dictionaries
        """
        task_dir = self.data_dir / task_type
        if not task_dir.exists():
            raise ValueError(f"Task type directory does not exist: {task_dir}")
        
        tasks = []
        json_files = sorted(task_dir.glob('*.json'))
        
        for json_file in json_files:
            try:
                task = self.load_task(json_file)
                tasks.append(task)
            except Exception as e:
                print(f"Warning: Failed to load {json_file}: {e}")
        
        return tasks
    
    def load_all_tasks(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        Load all tasks from all task type folders.
        
        Returns:
            Dictionary mapping task type names to lists of tasks
        """
        all_tasks = {}
        
        # Get all subdirectories in the data directory
        task_dirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
        
        for task_dir in sorted(task_dirs):
            task_type = task_dir.name
            try:
                tasks = self.load_task_type(task_type)
                if tasks:
                    all_tasks[task_type] = tasks
                    print(f"Loaded {len(tasks)} tasks from {task_type}")
            except Exception as e:
                print(f"Warning: Failed to load task type {task_type}: {e}")
        
        return all_tasks
    
    def get_task_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the loaded tasks.
        
        Returns:
            Dictionary containing task statistics
        """
        all_tasks = self.load_all_tasks()
        
        stats = {
            'task_types': list(all_tasks.keys()),
            'num_task_types': len(all_tasks),
            'tasks_per_type': {},
            'total_tasks': 0
        }
        
        for task_type, tasks in all_tasks.items():
            stats['tasks_per_type'][task_type] = len(tasks)
            stats['total_tasks'] += len(tasks)
        
        return stats


def compare_outputs(predicted: List[List[int]], expected: List[List[int]]) -> Dict[str, Any]:
    """
    Compare predicted output with expected output.
    
    Args:
        predicted: Predicted output array
        expected: Expected output array
        
    Returns:
        Dictionary containing comparison results
    """
    if predicted is None:
        return {
            'correct': False,
            'exact_match': False,
            'error': 'Prediction is None'
        }
    
    try:
        # Check if dimensions match
        if len(predicted) != len(expected):
            return {
                'correct': False,
                'exact_match': False,
                'error': f'Dimension mismatch: predicted has {len(predicted)} rows, expected has {len(expected)} rows'
            }
        
        # Check exact match
        exact_match = predicted == expected
        
        # Calculate element-wise accuracy if dimensions match
        if len(predicted) > 0 and len(predicted[0]) == len(expected[0]):
            total_elements = sum(len(row) for row in expected)
            correct_elements = sum(
                1 for pred_row, exp_row in zip(predicted, expected)
                for pred_val, exp_val in zip(pred_row, exp_row)
                if pred_val == exp_val
            )
            element_accuracy = correct_elements / total_elements if total_elements > 0 else 0.0
        else:
            element_accuracy = 0.0
            if len(predicted) > 0:
                return {
                    'correct': False,
                    'exact_match': False,
                    'error': f'Length mismatch: predicted row has {len(predicted[0])} elements, expected has {len(expected[0])} elements'
                }
        
        return {
            'correct': exact_match,
            'exact_match': exact_match,
            'element_accuracy': element_accuracy,
            'predicted': predicted,
            'expected': expected,
            'error': None
        }
    
    except Exception as e:
        return {
            'correct': False,
            'exact_match': False,
            'error': str(e)
        }

