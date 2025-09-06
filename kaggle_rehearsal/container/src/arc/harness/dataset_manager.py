"""
ARC Dataset Manager

Manages different ARC dataset types:
- ARC-AGI-1 (recorded) curated set with failure modes
- Mini-ARC (live) 5x5 subset for real-time demo
- Holdout slices for rehearsal and validation
- Usage tracking and analytics
"""

import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
import hashlib
from datetime import datetime, timedelta

from .task_loader import TaskLoader, ARCTask, FailureMode

logger = logging.getLogger(__name__)


class DatasetType(Enum):
    """Types of ARC datasets."""
    ARC_AGI_1 = "arc_agi_1"  # Official recorded dataset
    MINI_ARC = "mini_arc"    # Live 5x5 subset
    HOLDOUT = "holdout"      # Private evaluation set
    CUSTOM = "custom"        # Custom task collections


@dataclass
class DatasetConfig:
    """Configuration for dataset loading and management."""
    arc_agi_1_path: Optional[Path] = None
    mini_arc_path: Optional[Path] = None
    holdout_path: Optional[Path] = None
    cache_dir: Path = field(default_factory=lambda: Path("./cache/datasets"))
    enable_curation: bool = True
    failure_mode_themes: List[str] = field(default_factory=lambda: [
        'multi_step_transforms', 
        'size_ood', 
        'decoy_patterns'
    ])


@dataclass
class DatasetSplit:
    """Represents a split of tasks (train/validation/test)."""
    name: str
    tasks: Dict[str, ARCTask]
    metadata: Dict = field(default_factory=dict)
    
    @property
    def size(self) -> int:
        return len(self.tasks)
    
    def get_task_ids(self) -> List[str]:
        return list(self.tasks.keys())


@dataclass
class UsageRecord:
    """Records usage of a specific task."""
    task_id: str
    dataset_type: DatasetType
    timestamp: datetime
    performance: Dict  # Success, attempts, cost, etc.
    session_id: str
    

class DatasetManager:
    """Manages ARC datasets for evaluation and demo scenarios."""
    
    def __init__(self, config: DatasetConfig):
        self.config = config
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.task_loader = TaskLoader(cache_dir=config.cache_dir)
        self.datasets: Dict[DatasetType, Dict[str, ARCTask]] = {}
        self.dataset_splits: Dict[str, DatasetSplit] = {}
        self.usage_history: List[UsageRecord] = []
        
        # Load usage history from cache
        self._load_usage_history()
    
    def get_recorded_dataset(
        self, 
        failure_modes: Optional[List[str]] = None,
        max_tasks_per_mode: int = 50
    ) -> Dict[str, DatasetSplit]:
        """
        Get ARC-AGI-1 curated dataset organized by failure modes.
        
        Args:
            failure_modes: Specific failure modes to include
            max_tasks_per_mode: Maximum tasks per failure mode
            
        Returns:
            Dictionary of failure mode names to DatasetSplit objects
        """
        logger.info("Loading recorded dataset (ARC-AGI-1)")
        
        if DatasetType.ARC_AGI_1 not in self.datasets:
            if not self.config.arc_agi_1_path:
                raise ValueError("ARC-AGI-1 path not configured")
            
            tasks = self.task_loader.load_arc_agi_tasks(self.config.arc_agi_1_path)
            self.datasets[DatasetType.ARC_AGI_1] = tasks
        
        # Apply failure mode curation
        failure_modes = failure_modes or self.config.failure_mode_themes
        curated_tasks = self.task_loader.curate_failure_modes(
            self.datasets[DatasetType.ARC_AGI_1]
        )
        
        dataset_splits = {}
        for mode_name in failure_modes:
            if mode_name in curated_tasks:
                mode_tasks = curated_tasks[mode_name][:max_tasks_per_mode]
                
                tasks_dict = {task.task_id: task for task in mode_tasks}
                
                dataset_splits[mode_name] = DatasetSplit(
                    name=f"recorded_{mode_name}",
                    tasks=tasks_dict,
                    metadata={
                        'dataset_type': DatasetType.ARC_AGI_1,
                        'failure_mode': mode_name,
                        'total_available': len(curated_tasks[mode_name]),
                        'selected_count': len(mode_tasks)
                    }
                )
        
        logger.info(f"Created {len(dataset_splits)} recorded dataset splits")
        return dataset_splits
    
    def get_live_dataset(
        self, 
        max_tasks: int = 100,
        ensure_5x5: bool = True
    ) -> DatasetSplit:
        """
        Get Mini-ARC dataset for live demonstrations.
        
        Args:
            max_tasks: Maximum number of tasks to include
            ensure_5x5: Ensure all tasks fit 5x5 constraint
            
        Returns:
            DatasetSplit with Mini-ARC tasks
        """
        logger.info("Loading live dataset (Mini-ARC)")
        
        if DatasetType.MINI_ARC not in self.datasets:
            if not self.config.mini_arc_path:
                # Fall back to filtering ARC-AGI-1 for 5x5 compatible tasks
                if DatasetType.ARC_AGI_1 not in self.datasets:
                    self.get_recorded_dataset()  # Load ARC-AGI-1 first
                
                all_tasks = self.datasets[DatasetType.ARC_AGI_1]
                mini_arc_tasks = {
                    task_id: task for task_id, task in all_tasks.items()
                    if task.is_mini_arc_compatible
                }
                
                logger.info(f"Filtered {len(mini_arc_tasks)} Mini-ARC compatible tasks from ARC-AGI-1")
            else:
                mini_arc_tasks = self.task_loader.load_mini_arc_tasks(self.config.mini_arc_path)
            
            self.datasets[DatasetType.MINI_ARC] = mini_arc_tasks
        
        # Select subset for live use
        tasks = self.datasets[DatasetType.MINI_ARC]
        
        if ensure_5x5:
            tasks = {
                task_id: task for task_id, task in tasks.items()
                if task.is_mini_arc_compatible
            }
        
        # Limit to max_tasks
        selected_tasks = dict(list(tasks.items())[:max_tasks])
        
        return DatasetSplit(
            name="live_mini_arc",
            tasks=selected_tasks,
            metadata={
                'dataset_type': DatasetType.MINI_ARC,
                'max_grid_size': (5, 5),
                'total_available': len(tasks),
                'selected_count': len(selected_tasks)
            }
        )
    
    def get_holdout_slice(
        self, 
        holdout_ratio: float = 0.2,
        seed: int = 42
    ) -> DatasetSplit:
        """
        Get private holdout slice for rehearsal and validation.
        
        Args:
            holdout_ratio: Fraction of tasks to hold out
            seed: Random seed for reproducible splits
            
        Returns:
            DatasetSplit with holdout tasks
        """
        logger.info(f"Creating holdout slice with {holdout_ratio:.1%} of tasks")
        
        # Use ARC-AGI-1 as source for holdout
        if DatasetType.ARC_AGI_1 not in self.datasets:
            self.get_recorded_dataset()
        
        all_tasks = list(self.datasets[DatasetType.ARC_AGI_1].values())
        
        # Deterministic split based on task ID hash
        np.random.seed(seed)
        task_ids = [task.task_id for task in all_tasks]
        
        # Use hash for consistent splits across runs
        def task_hash(task_id: str) -> float:
            return int(hashlib.md5(task_id.encode()).hexdigest(), 16) / (2**128)
        
        holdout_tasks = {}
        for task in all_tasks:
            if task_hash(task.task_id) < holdout_ratio:
                holdout_tasks[task.task_id] = task
        
        return DatasetSplit(
            name="holdout_validation",
            tasks=holdout_tasks,
            metadata={
                'dataset_type': DatasetType.HOLDOUT,
                'holdout_ratio': holdout_ratio,
                'seed': seed,
                'total_available': len(all_tasks),
                'holdout_count': len(holdout_tasks)
            }
        )
    
    def track_usage_patterns(
        self, 
        task_id: str, 
        performance: Dict,
        dataset_type: DatasetType = DatasetType.ARC_AGI_1,
        session_id: Optional[str] = None
    ):
        """
        Track usage patterns for tasks.
        
        Args:
            task_id: ID of the task that was used
            performance: Performance metrics (success, cost, etc.)
            dataset_type: Which dataset the task came from
            session_id: Session identifier for grouping
        """
        if session_id is None:
            session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        usage_record = UsageRecord(
            task_id=task_id,
            dataset_type=dataset_type,
            timestamp=datetime.now(),
            performance=performance,
            session_id=session_id
        )
        
        self.usage_history.append(usage_record)
        self._save_usage_history()
        
        logger.debug(f"Tracked usage for task {task_id}")
    
    def get_usage_analytics(self, days_back: int = 30) -> Dict:
        """
        Get usage analytics and patterns.
        
        Args:
            days_back: Number of days to look back
            
        Returns:
            Dictionary with usage statistics
        """
        cutoff_date = datetime.now() - timedelta(days=days_back)
        recent_usage = [
            record for record in self.usage_history
            if record.timestamp >= cutoff_date
        ]
        
        if not recent_usage:
            return {'message': 'No usage data in specified timeframe'}
        
        # Task popularity
        task_counts = {}
        success_rates = {}
        avg_costs = {}
        
        for record in recent_usage:
            task_id = record.task_id
            task_counts[task_id] = task_counts.get(task_id, 0) + 1
            
            # Track success rates
            if task_id not in success_rates:
                success_rates[task_id] = []
            success_rates[task_id].append(record.performance.get('success', False))
            
            # Track costs
            if task_id not in avg_costs:
                avg_costs[task_id] = []
            avg_costs[task_id].append(record.performance.get('total_cost', 0))
        
        # Compute statistics
        most_used_tasks = sorted(task_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        
        task_success_rates = {
            task_id: np.mean(successes) 
            for task_id, successes in success_rates.items()
        }
        
        task_avg_costs = {
            task_id: np.mean(costs) 
            for task_id, costs in avg_costs.items()
        }
        
        return {
            'total_sessions': len(set(r.session_id for r in recent_usage)),
            'total_task_runs': len(recent_usage),
            'unique_tasks_used': len(task_counts),
            'most_used_tasks': most_used_tasks,
            'overall_success_rate': np.mean([
                record.performance.get('success', False) 
                for record in recent_usage
            ]),
            'average_cost_per_task': np.mean([
                record.performance.get('total_cost', 0)
                for record in recent_usage
            ]),
            'task_success_rates': task_success_rates,
            'task_average_costs': task_avg_costs
        }
    
    def create_custom_split(
        self, 
        name: str,
        task_ids: List[str],
        source_datasets: Optional[List[DatasetType]] = None
    ) -> DatasetSplit:
        """
        Create custom dataset split from specific task IDs.
        
        Args:
            name: Name for the custom split
            task_ids: List of task IDs to include
            source_datasets: Which datasets to search in
            
        Returns:
            DatasetSplit with selected tasks
        """
        if source_datasets is None:
            source_datasets = [DatasetType.ARC_AGI_1, DatasetType.MINI_ARC]
        
        # Ensure source datasets are loaded
        for dataset_type in source_datasets:
            if dataset_type not in self.datasets:
                if dataset_type == DatasetType.ARC_AGI_1:
                    self.get_recorded_dataset()
                elif dataset_type == DatasetType.MINI_ARC:
                    self.get_live_dataset()
        
        # Collect tasks from all source datasets
        all_available_tasks = {}
        for dataset_type in source_datasets:
            if dataset_type in self.datasets:
                all_available_tasks.update(self.datasets[dataset_type])
        
        # Select requested tasks
        selected_tasks = {}
        missing_tasks = []
        
        for task_id in task_ids:
            if task_id in all_available_tasks:
                selected_tasks[task_id] = all_available_tasks[task_id]
            else:
                missing_tasks.append(task_id)
        
        if missing_tasks:
            logger.warning(f"Could not find tasks: {missing_tasks}")
        
        split = DatasetSplit(
            name=name,
            tasks=selected_tasks,
            metadata={
                'dataset_type': DatasetType.CUSTOM,
                'requested_tasks': len(task_ids),
                'found_tasks': len(selected_tasks),
                'missing_tasks': missing_tasks,
                'source_datasets': [dt.value for dt in source_datasets]
            }
        )
        
        self.dataset_splits[name] = split
        return split
    
    def get_dataset_statistics(self) -> Dict:
        """Get comprehensive statistics about loaded datasets."""
        stats = {
            'loaded_datasets': {},
            'total_tasks_available': 0,
            'dataset_overlaps': {}
        }
        
        for dataset_type, tasks in self.datasets.items():
            dataset_stats = self.task_loader.get_task_statistics(tasks)
            stats['loaded_datasets'][dataset_type.value] = dataset_stats
            stats['total_tasks_available'] += len(tasks)
        
        # Check for overlaps between datasets
        if len(self.datasets) > 1:
            dataset_items = list(self.datasets.items())
            for i, (type1, tasks1) in enumerate(dataset_items):
                for j, (type2, tasks2) in enumerate(dataset_items[i+1:], i+1):
                    overlap = set(tasks1.keys()) & set(tasks2.keys())
                    if overlap:
                        stats['dataset_overlaps'][f"{type1.value}_vs_{type2.value}"] = len(overlap)
        
        return stats
    
    def _load_usage_history(self):
        """Load usage history from cache file."""
        cache_file = self.config.cache_dir / "usage_history.json"
        if cache_file.exists():
            try:
                with open(cache_file, 'r') as f:
                    data = json.load(f)
                
                self.usage_history = [
                    UsageRecord(
                        task_id=record['task_id'],
                        dataset_type=DatasetType(record['dataset_type']),
                        timestamp=datetime.fromisoformat(record['timestamp']),
                        performance=record['performance'],
                        session_id=record['session_id']
                    )
                    for record in data
                ]
                
                logger.info(f"Loaded {len(self.usage_history)} usage records from cache")
                
            except Exception as e:
                logger.warning(f"Could not load usage history: {e}")
                self.usage_history = []
    
    def _save_usage_history(self):
        """Save usage history to cache file."""
        cache_file = self.config.cache_dir / "usage_history.json"
        
        try:
            data = [
                {
                    'task_id': record.task_id,
                    'dataset_type': record.dataset_type.value,
                    'timestamp': record.timestamp.isoformat(),
                    'performance': record.performance,
                    'session_id': record.session_id
                }
                for record in self.usage_history
            ]
            
            with open(cache_file, 'w') as f:
                json.dump(data, f, indent=2)
                
        except Exception as e:
            logger.warning(f"Could not save usage history: {e}")
    
    def clear_cache(self):
        """Clear all cached data."""
        logger.info("Clearing dataset cache")
        self.datasets.clear()
        self.dataset_splits.clear()
        
        # Optionally clear cache files
        if self.config.cache_dir.exists():
            for cache_file in self.config.cache_dir.glob("*.json"):
                cache_file.unlink()
        
        logger.info("Dataset cache cleared")