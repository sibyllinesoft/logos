"""
ARC Dataset Loaders and Task Harness

This module provides dataset loading functionality for both full ARC-AGI tasks
and Mini-ARC (5x5) tasks for low-latency live demos. Includes task curation
utilities for demonstrating failure modes.
"""

from typing import List, Dict, Any, Optional, Iterator, Tuple, Union
import json
import os
import glob
import random
import numpy as np
from pathlib import Path
from dataclasses import dataclass

from .solver import ARCTask, ARCResult, ARCSolver


@dataclass
class TaskMetadata:
    """Metadata for ARC tasks including failure modes and difficulty."""
    task_id: str
    source: str  # 'ARC-AGI-1', 'ARC-AGI-2', 'Mini-ARC'
    difficulty: str  # 'easy', 'medium', 'hard'
    failure_modes: List[str]  # ['multi_step', 'size_ood', 'decoys']
    grid_size: Tuple[int, int]  # (height, width)
    num_train_examples: int
    num_test_examples: int
    transformation_type: Optional[str] = None
    notes: Optional[str] = None


class ARCDatasetLoader:
    """
    Loads ARC tasks from various sources including official datasets
    and curated subsets for specific evaluation scenarios.
    """
    
    def __init__(self, data_directory: Optional[str] = None):
        """
        Initialize dataset loader.
        
        Args:
            data_directory: Root directory containing ARC datasets
        """
        self.data_directory = Path(data_directory) if data_directory else Path("data/arc")
        self.task_cache: Dict[str, ARCTask] = {}
        self.metadata_cache: Dict[str, TaskMetadata] = {}
    
    def load_arc_agi_tasks(self, subset: str = "training") -> Dict[str, ARCTask]:
        """
        Load tasks from official ARC-AGI dataset.
        
        Args:
            subset: 'training', 'evaluation', or 'test'
            
        Returns:
            Dictionary mapping task_id to ARCTask
        """
        tasks = {}
        
        # Look for standard ARC-AGI file structure
        arc_path = self.data_directory / "ARC-AGI"
        if not arc_path.exists():
            print(f"Warning: ARC-AGI directory not found at {arc_path}")
            return tasks
        
        subset_path = arc_path / f"{subset}"
        if not subset_path.exists():
            print(f"Warning: Subset directory not found at {subset_path}")
            return tasks
        
        # Load all JSON files in subset directory
        for json_file in subset_path.glob("*.json"):
            task_id = json_file.stem
            
            try:
                with open(json_file, 'r') as f:
                    task_data = json.load(f)
                
                task = self._parse_arc_json(task_data, task_id)
                tasks[task_id] = task
                
                # Cache metadata
                metadata = self._extract_metadata(task, task_id, "ARC-AGI-1")
                self.metadata_cache[task_id] = metadata
                
            except Exception as e:
                print(f"Error loading task {task_id}: {str(e)}")
        
        print(f"Loaded {len(tasks)} tasks from ARC-AGI {subset}")
        return tasks
    
    def load_mini_arc_tasks(self) -> Dict[str, ARCTask]:
        """
        Load Mini-ARC tasks (5x5 grids for low latency).
        
        Returns:
            Dictionary mapping task_id to ARCTask
        """
        tasks = {}
        
        # Look for Mini-ARC files
        mini_arc_path = self.data_directory / "mini-arc"
        if not mini_arc_path.exists():
            print(f"Mini-ARC directory not found at {mini_arc_path}")
            # Generate synthetic Mini-ARC tasks if not available
            return self._generate_mini_arc_tasks()
        
        for json_file in mini_arc_path.glob("*.json"):
            task_id = json_file.stem
            
            try:
                with open(json_file, 'r') as f:
                    task_data = json.load(f)
                
                task = self._parse_arc_json(task_data, f"mini_{task_id}")
                
                # Ensure grids are 5x5 or smaller
                if self._is_mini_arc_compatible(task):
                    tasks[f"mini_{task_id}"] = task
                    
                    # Cache metadata
                    metadata = self._extract_metadata(task, f"mini_{task_id}", "Mini-ARC")
                    self.metadata_cache[f"mini_{task_id}"] = metadata
                
            except Exception as e:
                print(f"Error loading Mini-ARC task {task_id}: {str(e)}")
        
        print(f"Loaded {len(tasks)} Mini-ARC tasks")
        return tasks
    
    def curate_failure_mode_tasks(self) -> Dict[str, List[str]]:
        """
        Curate specific tasks that demonstrate the three main failure modes:
        1. Multi-step transforms
        2. Size generalization (OOD)  
        3. Decoy resistance
        
        Returns:
            Dictionary mapping failure mode to list of task IDs
        """
        failure_tasks = {
            'multi_step': [],
            'size_ood': [],
            'decoys': []
        }
        
        # Load task metadata if not cached
        if not self.metadata_cache:
            self.load_arc_agi_tasks("training")
        
        # Classify tasks by failure mode based on heuristics
        for task_id, metadata in self.metadata_cache.items():
            # Multi-step: Complex transformations with multiple operations
            if (metadata.num_train_examples >= 3 and 
                metadata.transformation_type in ['composition', 'multi_operation']):
                failure_tasks['multi_step'].append(task_id)
            
            # Size OOD: Different grid sizes between train and test
            if 'size_variation' in metadata.failure_modes:
                failure_tasks['size_ood'].append(task_id)
            
            # Decoys: Tasks with distracting elements
            if 'distractors' in metadata.failure_modes or metadata.difficulty == 'hard':
                failure_tasks['decoys'].append(task_id)
        
        # If heuristic classification doesn't find enough, use known examples
        if len(failure_tasks['multi_step']) < 3:
            failure_tasks['multi_step'] = self._get_known_multi_step_tasks()
        
        if len(failure_tasks['size_ood']) < 3:
            failure_tasks['size_ood'] = self._get_known_size_ood_tasks()
        
        if len(failure_tasks['decoys']) < 3:
            failure_tasks['decoys'] = self._get_known_decoy_tasks()
        
        return failure_tasks
    
    def create_live_demo_set(self, num_tasks: int = 5) -> List[ARCTask]:
        """
        Create a curated set of tasks for live demonstrations.
        Optimized for quick execution and clear visualization.
        
        Args:
            num_tasks: Number of tasks to include
            
        Returns:
            List of demo-ready ARC tasks
        """
        # Prefer Mini-ARC tasks for speed
        mini_tasks = self.load_mini_arc_tasks()
        
        if len(mini_tasks) >= num_tasks:
            # Select diverse Mini-ARC tasks
            selected_ids = random.sample(list(mini_tasks.keys()), num_tasks)
            return [mini_tasks[task_id] for task_id in selected_ids]
        
        # Fallback to small ARC-AGI tasks
        arc_tasks = self.load_arc_agi_tasks("training")
        small_tasks = {
            task_id: task for task_id, task in arc_tasks.items()
            if self._is_suitable_for_demo(task)
        }
        
        if small_tasks:
            selected_ids = random.sample(list(small_tasks.keys()), 
                                       min(num_tasks, len(small_tasks)))
            return [small_tasks[task_id] for task_id in selected_ids]
        
        # Generate synthetic tasks if no suitable tasks found
        return self._generate_demo_tasks(num_tasks)
    
    def _parse_arc_json(self, task_data: Dict[str, Any], task_id: str) -> ARCTask:
        """Parse ARC task from JSON format."""
        from .solver import load_arc_task_from_json
        return load_arc_task_from_json(task_data, task_id)
    
    def _extract_metadata(self, task: ARCTask, task_id: str, source: str) -> TaskMetadata:
        """Extract metadata from ARC task."""
        # Calculate grid sizes
        if task.train_pairs:
            sample_input = task.train_pairs[0][0]
            grid_size = sample_input.shape
        else:
            grid_size = (0, 0)
        
        # Analyze for failure modes (simplified heuristics)
        failure_modes = []
        
        # Check for size variations
        sizes = []
        for input_grid, output_grid in task.train_pairs:
            sizes.append((input_grid.shape, output_grid.shape))
        
        if len(set(sizes)) > 1:
            failure_modes.append('size_variation')
        
        # Estimate difficulty
        complexity = len(task.train_pairs) + np.prod(grid_size) / 100
        if complexity < 2:
            difficulty = 'easy'
        elif complexity < 5:
            difficulty = 'medium'  
        else:
            difficulty = 'hard'
        
        return TaskMetadata(
            task_id=task_id,
            source=source,
            difficulty=difficulty,
            failure_modes=failure_modes,
            grid_size=grid_size,
            num_train_examples=len(task.train_pairs),
            num_test_examples=len(task.test_inputs)
        )
    
    def _is_mini_arc_compatible(self, task: ARCTask) -> bool:
        """Check if task is compatible with Mini-ARC constraints."""
        for input_grid, output_grid in task.train_pairs:
            if input_grid.shape[0] > 5 or input_grid.shape[1] > 5:
                return False
            if output_grid.shape[0] > 5 or output_grid.shape[1] > 5:
                return False
        
        for test_input in task.test_inputs:
            if test_input.shape[0] > 5 or test_input.shape[1] > 5:
                return False
        
        return True
    
    def _is_suitable_for_demo(self, task: ARCTask) -> bool:
        """Check if task is suitable for live demo."""
        # Prefer smaller grids and fewer examples for speed
        if len(task.train_pairs) > 4:
            return False
        
        for input_grid, output_grid in task.train_pairs:
            if input_grid.shape[0] > 10 or input_grid.shape[1] > 10:
                return False
            if output_grid.shape[0] > 10 or output_grid.shape[1] > 10:
                return False
        
        return True
    
    def _generate_mini_arc_tasks(self) -> Dict[str, ARCTask]:
        """Generate synthetic Mini-ARC tasks."""
        tasks = {}
        
        # Simple pattern tasks for demo
        tasks['mini_mirror_h'] = self._create_mirror_task('horizontal')
        tasks['mini_mirror_v'] = self._create_mirror_task('vertical')
        tasks['mini_rotate_90'] = self._create_rotate_task(90)
        tasks['mini_color_map'] = self._create_color_map_task()
        tasks['mini_translate'] = self._create_translate_task()
        
        return tasks
    
    def _create_mirror_task(self, axis: str) -> ARCTask:
        """Create a simple mirror transformation task."""
        # Training examples
        train_pairs = []
        
        for i in range(2):
            # Create random 3x3 pattern
            input_grid = np.random.randint(0, 4, (3, 3))
            if axis == 'horizontal':
                output_grid = np.fliplr(input_grid)
            else:  # vertical
                output_grid = np.flipud(input_grid)
            
            train_pairs.append((input_grid, output_grid))
        
        # Test example
        test_input = np.array([
            [1, 2, 0],
            [1, 0, 0], 
            [0, 0, 3]
        ])
        
        if axis == 'horizontal':
            test_output = np.fliplr(test_input)
        else:
            test_output = np.flipud(test_input)
        
        return ARCTask(
            train_pairs=train_pairs,
            test_inputs=[test_input],
            test_outputs=[test_output],
            task_id=f"mini_mirror_{axis}"
        )
    
    def _create_rotate_task(self, angle: int) -> ARCTask:
        """Create a rotation transformation task."""
        train_pairs = []
        
        for i in range(2):
            input_grid = np.random.randint(0, 4, (3, 3))
            output_grid = np.rot90(input_grid, k=angle//90)
            train_pairs.append((input_grid, output_grid))
        
        test_input = np.array([
            [1, 2, 3],
            [4, 0, 5],
            [6, 7, 8]
        ])
        test_output = np.rot90(test_input, k=angle//90)
        
        return ARCTask(
            train_pairs=train_pairs,
            test_inputs=[test_input],
            test_outputs=[test_output],
            task_id=f"mini_rotate_{angle}"
        )
    
    def _create_color_map_task(self) -> ARCTask:
        """Create a color mapping task."""
        # Simple color swap: 1->2, 2->1
        train_pairs = []
        
        for i in range(2):
            input_grid = np.random.choice([0, 1, 2], (3, 3))
            output_grid = input_grid.copy()
            output_grid[input_grid == 1] = 2
            output_grid[input_grid == 2] = 1
            train_pairs.append((input_grid, output_grid))
        
        test_input = np.array([
            [1, 0, 2],
            [2, 1, 0],
            [0, 2, 1]
        ])
        test_output = test_input.copy()
        test_output[test_input == 1] = 2
        test_output[test_input == 2] = 1
        
        return ARCTask(
            train_pairs=train_pairs,
            test_inputs=[test_input],
            test_outputs=[test_output],
            task_id="mini_color_map"
        )
    
    def _create_translate_task(self) -> ARCTask:
        """Create a translation task."""
        train_pairs = []
        
        for i in range(2):
            input_grid = np.zeros((4, 4), dtype=int)
            # Place a small pattern
            input_grid[0:2, 0:2] = np.random.randint(1, 4, (2, 2))
            
            # Translate by (1, 1)
            output_grid = np.zeros((4, 4), dtype=int)
            output_grid[1:3, 1:3] = input_grid[0:2, 0:2]
            
            train_pairs.append((input_grid, output_grid))
        
        test_input = np.array([
            [1, 2, 0, 0],
            [3, 4, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0]
        ])
        test_output = np.array([
            [0, 0, 0, 0],
            [0, 1, 2, 0],
            [0, 3, 4, 0], 
            [0, 0, 0, 0]
        ])
        
        return ARCTask(
            train_pairs=train_pairs,
            test_inputs=[test_input],
            test_outputs=[test_output],
            task_id="mini_translate"
        )
    
    def _generate_demo_tasks(self, num_tasks: int) -> List[ARCTask]:
        """Generate synthetic tasks for demo."""
        tasks = []
        mini_tasks = self._generate_mini_arc_tasks()
        
        task_list = list(mini_tasks.values())
        return task_list[:min(num_tasks, len(task_list))]
    
    def _get_known_multi_step_tasks(self) -> List[str]:
        """Return known task IDs for multi-step transformations."""
        # These would be manually curated task IDs known to require multiple steps
        return ['08ed6ac7', '1e0a9b12', '3ac3eb23']  # Example IDs
    
    def _get_known_size_ood_tasks(self) -> List[str]:
        """Return known task IDs for size OOD."""
        return ['25ff71a9', '3906de3d', '44f52bb0']  # Example IDs
    
    def _get_known_decoy_tasks(self) -> List[str]:
        """Return known task IDs with decoy elements."""
        return ['007bbfb7', '017c7c7b', '025d127b']  # Example IDs


class TaskHarness:
    """
    Test harness for running ARC solver on curated task sets
    with comprehensive evaluation and logging.
    """
    
    def __init__(self, solver: ARCSolver, loader: ARCDatasetLoader):
        """
        Initialize task harness.
        
        Args:
            solver: ARC solver to evaluate
            loader: Dataset loader for tasks
        """
        self.solver = solver
        self.loader = loader
        self.results_history: List[Dict[str, Any]] = []
    
    def run_m1_evaluation(self) -> Dict[str, Any]:
        """
        Run Milestone 1 evaluation: solve ≥4/8 curated ARC-AGI-1 tasks.
        
        Returns:
            Evaluation results with metrics
        """
        print("Running M1 Evaluation: Curated ARC-AGI-1 Tasks")
        
        # Get failure mode tasks
        failure_tasks = self.loader.curate_failure_mode_tasks()
        
        # Select 8 tasks total (2-3 from each failure mode)
        evaluation_tasks = []
        task_labels = []
        
        for mode, task_ids in failure_tasks.items():
            selected = task_ids[:3] if len(task_ids) >= 3 else task_ids
            evaluation_tasks.extend(selected)
            task_labels.extend([mode] * len(selected))
        
        # Limit to 8 tasks
        evaluation_tasks = evaluation_tasks[:8]
        task_labels = task_labels[:8]
        
        print(f"Evaluating on {len(evaluation_tasks)} tasks")
        
        # Load tasks
        arc_tasks = self.loader.load_arc_agi_tasks("training")
        test_tasks = []
        
        for task_id in evaluation_tasks:
            if task_id in arc_tasks:
                test_tasks.append(arc_tasks[task_id])
            else:
                print(f"Warning: Task {task_id} not found")
        
        # Run evaluation
        results = self.solver.solve_batch(test_tasks)
        
        # Analyze results
        success_count = sum(1 for r in results if r.success)
        success_rate = success_count / len(results) if results else 0
        
        evaluation_result = {
            'milestone': 'M1',
            'total_tasks': len(results),
            'successful_tasks': success_count,
            'success_rate': success_rate,
            'target_success_rate': 0.5,  # ≥4/8 = 50%
            'milestone_achieved': success_rate >= 0.5,
            'task_results': results,
            'failure_mode_breakdown': self._analyze_by_failure_mode(results, task_labels),
            'solver_stats': self.solver.get_statistics()
        }
        
        self.results_history.append(evaluation_result)
        
        print(f"M1 Results: {success_count}/{len(results)} tasks solved ({success_rate:.1%})")
        print(f"Milestone M1 {'✅ ACHIEVED' if evaluation_result['milestone_achieved'] else '❌ NOT ACHIEVED'}")
        
        return evaluation_result
    
    def run_m2_live_demo(self) -> Dict[str, Any]:
        """
        Run Milestone 2 evaluation: real-time Mini-ARC demo.
        
        Returns:
            Live demo results with performance metrics
        """
        print("Running M2 Evaluation: Mini-ARC Live Demo")
        
        # Create demo task set
        demo_tasks = self.loader.create_live_demo_set(5)
        print(f"Running live demo on {len(demo_tasks)} Mini-ARC tasks")
        
        # Run with time constraints
        start_time = time.time()
        results = []
        
        for task in demo_tasks:
            task_start = time.time()
            result = self.solver.solve_task(task)
            task_time = time.time() - task_start
            
            # Check latency constraint (≤3s per attempt)
            avg_attempt_time = task_time / max(len(result.attempts), 1)
            meets_latency = avg_attempt_time <= 3.0
            
            result.metadata['meets_latency_constraint'] = meets_latency
            result.metadata['avg_attempt_time'] = avg_attempt_time
            
            results.append(result)
        
        total_time = time.time() - start_time
        
        # Analyze results
        success_count = sum(1 for r in results if r.success)
        success_rate = success_count / len(results) if results else 0
        latency_compliant = sum(1 for r in results 
                              if r.metadata.get('meets_latency_constraint', False))
        
        evaluation_result = {
            'milestone': 'M2',
            'total_tasks': len(results),
            'successful_tasks': success_count,
            'success_rate': success_rate,
            'target_success_rate': 0.6,  # ≥3/5 = 60%
            'latency_compliant_tasks': latency_compliant,
            'latency_compliance_rate': latency_compliant / len(results) if results else 0,
            'total_demo_time': total_time,
            'milestone_achieved': (success_rate >= 0.6 and 
                                 latency_compliant >= len(results) * 0.8),
            'task_results': results,
            'solver_stats': self.solver.get_statistics()
        }
        
        self.results_history.append(evaluation_result)
        
        print(f"M2 Results: {success_count}/{len(results)} tasks solved ({success_rate:.1%})")
        print(f"Latency: {latency_compliant}/{len(results)} tasks under 3s/attempt")
        print(f"Milestone M2 {'✅ ACHIEVED' if evaluation_result['milestone_achieved'] else '❌ NOT ACHIEVED'}")
        
        return evaluation_result
    
    def _analyze_by_failure_mode(self, 
                                results: List[ARCResult],
                                task_labels: List[str]) -> Dict[str, Dict[str, Any]]:
        """Analyze results broken down by failure mode."""
        analysis = {}
        
        for mode in ['multi_step', 'size_ood', 'decoys']:
            mode_results = [r for r, label in zip(results, task_labels) if label == mode]
            
            if mode_results:
                success_count = sum(1 for r in mode_results if r.success)
                analysis[mode] = {
                    'total': len(mode_results),
                    'successful': success_count,
                    'success_rate': success_count / len(mode_results)
                }
            else:
                analysis[mode] = {'total': 0, 'successful': 0, 'success_rate': 0.0}
        
        return analysis


def create_evaluation_harness(beam_size: int = 10) -> Tuple[ARCSolver, TaskHarness]:
    """Create solver and harness for evaluation."""
    from .solver import create_simple_arc_solver
    
    solver = create_simple_arc_solver(beam_size)
    loader = ARCDatasetLoader()
    harness = TaskHarness(solver, loader)
    
    return solver, harness


__all__ = [
    'ARCDatasetLoader', 'TaskHarness', 'TaskMetadata',
    'create_evaluation_harness'
]