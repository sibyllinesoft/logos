"""
ARC Task Loader

Handles loading and validation of ARC tasks from official datasets including
ARC-AGI-1 (recorded) and Mini-ARC (live) formats with failure mode curation.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ARCTask:
    """Represents a single ARC task with input/output pairs."""
    task_id: str
    train_pairs: List[Tuple[np.ndarray, np.ndarray]]
    test_inputs: List[np.ndarray]
    test_outputs: List[np.ndarray]
    metadata: Dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    @property
    def grid_size(self) -> Tuple[int, int]:
        """Return the maximum grid size across all examples."""
        max_height = max_width = 0
        for input_grid, output_grid in self.train_pairs:
            max_height = max(max_height, input_grid.shape[0], output_grid.shape[0])
            max_width = max(max_width, input_grid.shape[1], output_grid.shape[1])
        return max_height, max_width
    
    @property
    def is_mini_arc_compatible(self) -> bool:
        """Check if task fits Mini-ARC 5x5 constraints."""
        max_h, max_w = self.grid_size
        return max_h <= 5 and max_w <= 5


@dataclass
class FailureMode:
    """Represents a specific failure mode pattern in ARC tasks."""
    name: str
    description: str
    task_ids: List[str]
    characteristics: Dict


class TaskLoader:
    """Load and validate ARC tasks from various dataset formats."""
    
    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = cache_dir or Path("./cache/arc_tasks")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.loaded_tasks: Dict[str, ARCTask] = {}
        
        # Define known failure modes for ARC-AGI-1 curation
        self.failure_modes = {
            'multi_step_transforms': FailureMode(
                name="Multi-step Transforms",
                description="Tasks requiring sequential transformations",
                task_ids=[],  # Will be populated during curation
                characteristics={'min_transform_steps': 2}
            ),
            'size_ood': FailureMode(
                name="Size Out-of-Distribution", 
                description="Test grids significantly larger than training examples",
                task_ids=[],
                characteristics={'size_ratio_threshold': 1.5}
            ),
            'decoy_patterns': FailureMode(
                name="Decoy Patterns",
                description="Tasks with misleading visual patterns",
                task_ids=[],
                characteristics={'pattern_complexity': 'high'}
            )
        }
    
    def load_arc_agi_tasks(self, dataset_path: Path) -> Dict[str, ARCTask]:
        """
        Load official ARC-AGI-1 dataset tasks.
        
        Args:
            dataset_path: Path to ARC-AGI-1 dataset directory
            
        Returns:
            Dictionary mapping task_id to ARCTask objects
        """
        logger.info(f"Loading ARC-AGI-1 tasks from {dataset_path}")
        
        tasks = {}
        
        # Load training tasks
        train_path = dataset_path / "training"
        if train_path.exists():
            tasks.update(self._load_task_directory(train_path, "training"))
        
        # Load evaluation tasks  
        eval_path = dataset_path / "evaluation"
        if eval_path.exists():
            tasks.update(self._load_task_directory(eval_path, "evaluation"))
            
        # Load test tasks if available
        test_path = dataset_path / "test"
        if test_path.exists():
            tasks.update(self._load_task_directory(test_path, "test"))
        
        logger.info(f"Loaded {len(tasks)} ARC-AGI-1 tasks")
        self.loaded_tasks.update(tasks)
        return tasks
    
    def load_mini_arc_tasks(self, dataset_path: Path) -> Dict[str, ARCTask]:
        """
        Load Mini-ARC subset (5x5 grid constraint) tasks.
        
        Args:
            dataset_path: Path to Mini-ARC dataset directory
            
        Returns:
            Dictionary mapping task_id to ARCTask objects
        """
        logger.info(f"Loading Mini-ARC tasks from {dataset_path}")
        
        # Load tasks normally then filter for 5x5 constraint
        all_tasks = self._load_task_directory(dataset_path, "mini_arc")
        mini_arc_tasks = {}
        
        for task_id, task in all_tasks.items():
            if task.is_mini_arc_compatible:
                task.metadata['dataset_type'] = 'mini_arc'
                mini_arc_tasks[task_id] = task
            else:
                logger.debug(f"Task {task_id} exceeds 5x5 constraint, skipping")
        
        logger.info(f"Loaded {len(mini_arc_tasks)} Mini-ARC compatible tasks")
        self.loaded_tasks.update(mini_arc_tasks)
        return mini_arc_tasks
    
    def validate_task_format(self, task: ARCTask) -> Tuple[bool, List[str]]:
        """
        Validate ARC task format and structure.
        
        Args:
            task: ARCTask object to validate
            
        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []
        
        # Check basic structure
        if not task.train_pairs:
            errors.append("Task has no training pairs")
        
        if not task.test_inputs:
            errors.append("Task has no test inputs")
        
        # Validate training pairs
        for i, (input_grid, output_grid) in enumerate(task.train_pairs):
            if not isinstance(input_grid, np.ndarray):
                errors.append(f"Training pair {i} input is not numpy array")
            if not isinstance(output_grid, np.ndarray):
                errors.append(f"Training pair {i} output is not numpy array")
            
            # Check grid values are in valid range (0-9)
            if input_grid.max() > 9 or input_grid.min() < 0:
                errors.append(f"Training pair {i} input has invalid color values")
            if output_grid.max() > 9 or output_grid.min() < 0:
                errors.append(f"Training pair {i} output has invalid color values")
        
        # Validate test inputs
        for i, test_input in enumerate(task.test_inputs):
            if not isinstance(test_input, np.ndarray):
                errors.append(f"Test input {i} is not numpy array")
            if test_input.max() > 9 or test_input.min() < 0:
                errors.append(f"Test input {i} has invalid color values")
        
        # Check consistency: should have same number of test inputs and outputs
        if len(task.test_inputs) != len(task.test_outputs):
            errors.append("Mismatch between test inputs and outputs count")
        
        return len(errors) == 0, errors
    
    def curate_failure_modes(self, tasks: Dict[str, ARCTask]) -> Dict[str, List[ARCTask]]:
        """
        Curate tasks by failure mode patterns for evaluation.
        
        Args:
            tasks: Dictionary of tasks to analyze
            
        Returns:
            Dictionary mapping failure mode names to task lists
        """
        logger.info("Curating tasks by failure modes")
        
        failure_mode_tasks = {}
        
        for mode_name, failure_mode in self.failure_modes.items():
            mode_tasks = []
            
            if mode_name == 'multi_step_transforms':
                mode_tasks = self._identify_multi_step_tasks(tasks)
            elif mode_name == 'size_ood':
                mode_tasks = self._identify_size_ood_tasks(tasks)
            elif mode_name == 'decoy_patterns':
                mode_tasks = self._identify_decoy_pattern_tasks(tasks)
            
            failure_mode_tasks[mode_name] = mode_tasks
            failure_mode.task_ids = [t.task_id for t in mode_tasks]
        
        logger.info("Failure mode curation complete:")
        for mode_name, mode_tasks in failure_mode_tasks.items():
            logger.info(f"  {mode_name}: {len(mode_tasks)} tasks")
        
        return failure_mode_tasks
    
    def _load_task_directory(self, directory: Path, dataset_type: str) -> Dict[str, ARCTask]:
        """Load all JSON task files from a directory."""
        tasks = {}
        
        for task_file in directory.glob("*.json"):
            try:
                with open(task_file, 'r') as f:
                    task_data = json.load(f)
                
                task_id = task_file.stem
                task = self._parse_task_json(task_id, task_data, dataset_type)
                
                is_valid, errors = self.validate_task_format(task)
                if is_valid:
                    tasks[task_id] = task
                else:
                    logger.warning(f"Invalid task {task_id}: {errors}")
                    
            except Exception as e:
                logger.error(f"Error loading task {task_file}: {e}")
        
        return tasks
    
    def _parse_task_json(self, task_id: str, task_data: dict, dataset_type: str) -> ARCTask:
        """Parse JSON task data into ARCTask object."""
        # Parse training examples
        train_pairs = []
        for example in task_data.get('train', []):
            input_grid = np.array(example['input'])
            output_grid = np.array(example['output'])
            train_pairs.append((input_grid, output_grid))
        
        # Parse test examples
        test_inputs = []
        test_outputs = []
        for example in task_data.get('test', []):
            test_inputs.append(np.array(example['input']))
            test_outputs.append(np.array(example['output']))
        
        metadata = {
            'dataset_type': dataset_type,
            'source_file': f"{task_id}.json"
        }
        
        return ARCTask(
            task_id=task_id,
            train_pairs=train_pairs,
            test_inputs=test_inputs,
            test_outputs=test_outputs,
            metadata=metadata
        )
    
    def _identify_multi_step_tasks(self, tasks: Dict[str, ARCTask]) -> List[ARCTask]:
        """Identify tasks requiring multi-step transformations."""
        multi_step_tasks = []
        
        for task in tasks.values():
            # Heuristic: look for tasks where input/output differ significantly
            # indicating multiple transformation steps
            complexity_score = 0
            
            for input_grid, output_grid in task.train_pairs:
                # Count changed cells
                changes = np.sum(input_grid != output_grid)
                total_cells = input_grid.size
                change_ratio = changes / total_cells
                
                # High change ratio suggests complex transformation
                if change_ratio > 0.3:
                    complexity_score += 1
            
            # Tasks with consistent high complexity across examples
            if complexity_score >= len(task.train_pairs) * 0.7:
                multi_step_tasks.append(task)
        
        return multi_step_tasks
    
    def _identify_size_ood_tasks(self, tasks: Dict[str, ARCTask]) -> List[ARCTask]:
        """Identify tasks with size out-of-distribution patterns."""
        size_ood_tasks = []
        
        for task in tasks.values():
            # Calculate average training grid size
            train_sizes = []
            for input_grid, output_grid in task.train_pairs:
                train_sizes.append(input_grid.size)
                train_sizes.append(output_grid.size)
            
            avg_train_size = np.mean(train_sizes)
            
            # Check test sizes
            for test_input in task.test_inputs:
                test_size = test_input.size
                size_ratio = test_size / avg_train_size
                
                # Test significantly larger than training
                if size_ratio > 1.5:
                    size_ood_tasks.append(task)
                    break
        
        return size_ood_tasks
    
    def _identify_decoy_pattern_tasks(self, tasks: Dict[str, ARCTask]) -> List[ARCTask]:
        """Identify tasks with decoy patterns that mislead simple approaches."""
        decoy_tasks = []
        
        for task in tasks.values():
            # Heuristic: tasks where simple color/shape patterns don't generalize
            # Look for high color diversity and complex spatial relationships
            
            color_diversity_scores = []
            for input_grid, output_grid in task.train_pairs:
                # Count unique colors
                input_colors = len(np.unique(input_grid))
                output_colors = len(np.unique(output_grid))
                
                # High color diversity suggests complex patterns
                total_colors = input_colors + output_colors
                color_diversity_scores.append(total_colors)
            
            avg_diversity = np.mean(color_diversity_scores)
            
            # Tasks with high color diversity likely have decoy patterns
            if avg_diversity > 8:  # Threshold for high complexity
                decoy_tasks.append(task)
        
        return decoy_tasks
    
    def get_task_statistics(self, tasks: Dict[str, ARCTask]) -> Dict:
        """Generate statistics about loaded tasks."""
        stats = {
            'total_tasks': len(tasks),
            'mini_arc_compatible': 0,
            'avg_training_examples': 0,
            'avg_grid_size': (0, 0),
            'color_distribution': {},
            'size_distribution': {}
        }
        
        if not tasks:
            return stats
        
        training_counts = []
        grid_sizes = []
        all_colors = []
        
        for task in tasks.values():
            if task.is_mini_arc_compatible:
                stats['mini_arc_compatible'] += 1
            
            training_counts.append(len(task.train_pairs))
            
            max_h, max_w = task.grid_size
            grid_sizes.append((max_h, max_w))
            
            # Collect all colors used
            for input_grid, output_grid in task.train_pairs:
                all_colors.extend(input_grid.flatten())
                all_colors.extend(output_grid.flatten())
        
        stats['avg_training_examples'] = np.mean(training_counts)
        stats['avg_grid_size'] = tuple(np.mean(grid_sizes, axis=0))
        
        # Color usage statistics
        unique_colors, color_counts = np.unique(all_colors, return_counts=True)
        for color, count in zip(unique_colors, color_counts):
            stats['color_distribution'][int(color)] = int(count)
        
        return stats