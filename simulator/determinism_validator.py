#!/usr/bin/env python3
"""
Determinism Validation Framework for V5 Integration Pipeline.

This module provides comprehensive validation of deterministic behavior
across multiple experiment runs, with statistical analysis and acceptance criteria.
"""

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import warnings

import numpy as np
import structlog
import torch
from pydantic import BaseModel, Field

from .reproducibility import SeedManager, ManifestManager, ReproducibilityManifest

logger = structlog.get_logger(__name__)

# Acceptance criteria for determinism validation
DETERMINISM_THRESHOLDS = {
    "max_absolute_variance": 0.01,  # ≤1% absolute variance for key metrics
    "max_relative_variance": 0.005,  # ≤0.5% relative variance for secondary metrics
    "min_runs": 3,  # Minimum number of runs for validation
    "confidence_level": 0.95,  # Statistical confidence level
}


@dataclass
class MetricStats:
    """Statistical summary for a metric across multiple runs."""
    
    name: str
    values: List[float]
    mean: float = field(init=False)
    std: float = field(init=False)
    variance: float = field(init=False)
    min_value: float = field(init=False)
    max_value: float = field(init=False)
    range_value: float = field(init=False)
    coefficient_of_variation: float = field(init=False)
    
    def __post_init__(self):
        if not self.values:
            raise ValueError("Cannot compute stats for empty values list")
        
        self.mean = statistics.mean(self.values)
        self.std = statistics.stdev(self.values) if len(self.values) > 1 else 0.0
        self.variance = self.std ** 2
        self.min_value = min(self.values)
        self.max_value = max(self.values)
        self.range_value = self.max_value - self.min_value
        self.coefficient_of_variation = self.std / self.mean if self.mean != 0 else float('inf')
    
    def passes_threshold(self, threshold_type: str, threshold: float) -> bool:
        """Check if metric passes the specified threshold."""
        if threshold_type == "absolute_variance":
            return self.range_value <= threshold
        elif threshold_type == "relative_variance":
            return self.coefficient_of_variation <= threshold
        elif threshold_type == "std_dev":
            return self.std <= threshold
        else:
            raise ValueError(f"Unknown threshold type: {threshold_type}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "name": self.name,
            "values": self.values,
            "mean": self.mean,
            "std": self.std,
            "variance": self.variance,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "range_value": self.range_value,
            "coefficient_of_variation": self.coefficient_of_variation
        }


class DeterminismValidationResult(BaseModel):
    """Results from determinism validation experiments."""
    
    experiment_id: str = Field(description="Base experiment identifier")
    num_runs: int = Field(description="Number of validation runs performed")
    seed_used: int = Field(description="Seed used for all runs")
    passed_validation: bool = Field(description="Overall validation result")
    
    metric_stats: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict, 
        description="Statistical analysis per metric"
    )
    threshold_results: Dict[str, bool] = Field(
        default_factory=dict,
        description="Pass/fail results per threshold check"
    )
    failure_reasons: List[str] = Field(
        default_factory=list,
        description="Reasons for validation failures"
    )
    
    execution_times: List[float] = Field(
        default_factory=list,
        description="Execution time for each run"
    )
    
    validation_timestamp: str = Field(
        description="ISO timestamp of validation",
        default_factory=lambda: time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime())
    )


class DeterminismValidator:
    """Framework for validating deterministic behavior across multiple runs."""
    
    def __init__(
        self, 
        seed: int = 1337,
        thresholds: Optional[Dict[str, float]] = None,
        artifact_dir: Union[str, Path] = "artifacts"
    ):
        """Initialize determinism validator.
        
        Args:
            seed: Seed for reproducible experiments
            thresholds: Custom acceptance thresholds (uses defaults if None)
            artifact_dir: Directory for storing validation results
        """
        self.seed = seed
        self.thresholds = thresholds or DETERMINISM_THRESHOLDS.copy()
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(exist_ok=True, parents=True)
        
        self.seed_manager = SeedManager(seed)
        self.manifest_manager = ManifestManager(artifact_dir)
        
        logger.info(f"Initialized DeterminismValidator with seed {seed}")
    
    def run_determinism_experiment(
        self,
        experiment_function: Callable[[], Dict[str, float]],
        experiment_id: str,
        num_runs: int = 3,
        key_metrics: Optional[List[str]] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> DeterminismValidationResult:
        """Run multiple identical experiments to validate deterministic behavior.
        
        Args:
            experiment_function: Function that returns a dict of metric_name -> value
            experiment_id: Unique identifier for this experiment
            num_runs: Number of runs to perform
            key_metrics: List of metric names considered critical for determinism
            config: Additional configuration to include in manifest
            
        Returns:
            DeterminismValidationResult with statistical analysis
        """
        if num_runs < self.thresholds["min_runs"]:
            raise ValueError(f"num_runs ({num_runs}) must be >= {self.thresholds['min_runs']}")
        
        logger.info(f"Starting determinism validation for {experiment_id} ({num_runs} runs)")
        
        # Collect metrics from all runs
        all_metrics = []
        execution_times = []
        
        for run_idx in range(num_runs):
            run_id = f"{experiment_id}_run_{run_idx:03d}"
            logger.info(f"Executing run {run_idx + 1}/{num_runs}: {run_id}")
            
            # Set deterministic environment for this run
            with self.seed_manager.deterministic_context():
                start_time = time.time()
                
                try:
                    metrics = experiment_function()
                    execution_time = time.time() - start_time
                    execution_times.append(execution_time)
                    all_metrics.append(metrics)
                    
                    logger.info(f"Run {run_idx + 1} completed in {execution_time:.3f}s")
                    
                except Exception as e:
                    logger.error(f"Run {run_idx + 1} failed: {e}")
                    raise
        
        # Analyze metric variance across runs
        metric_stats = self._analyze_metric_variance(all_metrics, key_metrics)
        
        # Check thresholds
        threshold_results, failure_reasons = self._check_thresholds(metric_stats, key_metrics)
        
        # Overall validation result
        passed_validation = all(threshold_results.values()) and len(failure_reasons) == 0
        
        # Create validation result
        result = DeterminismValidationResult(
            experiment_id=experiment_id,
            num_runs=num_runs,
            seed_used=self.seed,
            passed_validation=passed_validation,
            metric_stats={name: stats.to_dict() for name, stats in metric_stats.items()},
            threshold_results=threshold_results,
            failure_reasons=failure_reasons,
            execution_times=execution_times
        )
        
        # Save validation results
        self._save_validation_result(result)
        
        # Generate and save manifest
        self._generate_validation_manifest(result, config)
        
        if passed_validation:
            logger.info(f"✅ Determinism validation PASSED for {experiment_id}")
        else:
            logger.error(f"❌ Determinism validation FAILED for {experiment_id}")
            for reason in failure_reasons:
                logger.error(f"  - {reason}")
        
        return result
    
    def _analyze_metric_variance(
        self, 
        all_metrics: List[Dict[str, float]], 
        key_metrics: Optional[List[str]] = None
    ) -> Dict[str, MetricStats]:
        """Analyze variance of metrics across runs."""
        if not all_metrics:
            return {}
        
        # Collect all unique metric names
        all_metric_names = set()
        for metrics in all_metrics:
            all_metric_names.update(metrics.keys())
        
        # Compute statistics for each metric
        metric_stats = {}
        for metric_name in sorted(all_metric_names):
            values = []
            for metrics in all_metrics:
                if metric_name in metrics:
                    values.append(float(metrics[metric_name]))
                else:
                    logger.warning(f"Metric {metric_name} missing from some runs")
            
            if values:
                stats = MetricStats(name=metric_name, values=values)
                metric_stats[metric_name] = stats
                
                logger.info(
                    f"Metric {metric_name}: "
                    f"mean={stats.mean:.6f}, "
                    f"std={stats.std:.6f}, "
                    f"range={stats.range_value:.6f}, "
                    f"cv={stats.coefficient_of_variation:.6f}"
                )
        
        return metric_stats
    
    def _check_thresholds(
        self, 
        metric_stats: Dict[str, MetricStats], 
        key_metrics: Optional[List[str]] = None
    ) -> Tuple[Dict[str, bool], List[str]]:
        """Check if metrics pass acceptance thresholds."""
        threshold_results = {}
        failure_reasons = []
        
        # Determine which metrics are key metrics (stricter thresholds)
        key_metrics = set(key_metrics or [])
        
        for metric_name, stats in metric_stats.items():
            is_key_metric = metric_name in key_metrics
            
            # Choose threshold based on metric importance
            if is_key_metric:
                abs_threshold = self.thresholds["max_absolute_variance"]
                rel_threshold = self.thresholds["max_relative_variance"]
                threshold_label = "key metric"
            else:
                # Use more lenient thresholds for secondary metrics
                abs_threshold = self.thresholds["max_absolute_variance"] * 2
                rel_threshold = self.thresholds["max_relative_variance"] * 2
                threshold_label = "secondary metric"
            
            # Check absolute variance (range)
            passes_abs = stats.passes_threshold("absolute_variance", abs_threshold)
            threshold_key = f"{metric_name}_absolute_variance"
            threshold_results[threshold_key] = passes_abs
            
            if not passes_abs:
                failure_reasons.append(
                    f"{threshold_label.capitalize()} '{metric_name}' absolute variance "
                    f"({stats.range_value:.6f}) exceeds threshold ({abs_threshold:.6f})"
                )
            
            # Check relative variance (coefficient of variation)
            passes_rel = stats.passes_threshold("relative_variance", rel_threshold)
            threshold_key = f"{metric_name}_relative_variance"
            threshold_results[threshold_key] = passes_rel
            
            if not passes_rel:
                failure_reasons.append(
                    f"{threshold_label.capitalize()} '{metric_name}' relative variance "
                    f"({stats.coefficient_of_variation:.6f}) exceeds threshold ({rel_threshold:.6f})"
                )
        
        return threshold_results, failure_reasons
    
    def _save_validation_result(self, result: DeterminismValidationResult) -> Path:
        """Save validation result to JSON file."""
        result_path = self.artifact_dir / f"determinism_validation_{result.experiment_id}.json"
        
        with open(result_path, 'w') as f:
            json.dump(result.dict(), f, indent=2, sort_keys=True)
        
        logger.info(f"Saved validation results to {result_path}")
        return result_path
    
    def _generate_validation_manifest(
        self, 
        result: DeterminismValidationResult, 
        config: Optional[Dict[str, Any]] = None
    ) -> None:
        """Generate manifest for determinism validation experiment."""
        manifest = self.manifest_manager.generate_manifest(
            experiment_id=f"determinism_validation_{result.experiment_id}",
            config=config or {},
            seed=self.seed
        )
        
        # Add validation results to manifest
        manifest.validation_results = {
            "determinism_validation": result.dict(),
            "validation_passed": result.passed_validation,
            "critical_failures": result.failure_reasons
        }
        
        # Add validation-specific metrics
        manifest.metrics.update({
            "num_validation_runs": result.num_runs,
            "avg_execution_time": statistics.mean(result.execution_times),
            "execution_time_variance": statistics.variance(result.execution_times) if len(result.execution_times) > 1 else 0.0
        })
        
        # Save manifest
        manifest_path = self.artifact_dir / f"determinism_manifest_{result.experiment_id}.json"
        self.manifest_manager.save_manifest(manifest, manifest_path)
    
    def load_validation_result(self, experiment_id: str) -> Optional[DeterminismValidationResult]:
        """Load previously saved validation result."""
        result_path = self.artifact_dir / f"determinism_validation_{experiment_id}.json"
        
        if not result_path.exists():
            logger.warning(f"Validation result not found: {result_path}")
            return None
        
        with open(result_path) as f:
            result_dict = json.load(f)
        
        return DeterminismValidationResult(**result_dict)
    
    def compare_validation_results(
        self, 
        experiment_ids: List[str]
    ) -> Dict[str, Any]:
        """Compare validation results across multiple experiments."""
        results = []
        for exp_id in experiment_ids:
            result = self.load_validation_result(exp_id)
            if result:
                results.append(result)
            else:
                logger.warning(f"Could not load results for {exp_id}")
        
        if len(results) < 2:
            raise ValueError("Need at least 2 results for comparison")
        
        comparison = {
            "experiments": experiment_ids,
            "all_passed": all(r.passed_validation for r in results),
            "pass_rates": [r.passed_validation for r in results],
            "execution_time_comparison": {
                exp_id: {
                    "mean_time": statistics.mean(result.execution_times),
                    "std_time": statistics.stdev(result.execution_times) if len(result.execution_times) > 1 else 0.0
                }
                for exp_id, result in zip(experiment_ids, results)
            },
            "common_metrics": self._find_common_metrics(results),
            "failure_summary": self._summarize_failures(results)
        }
        
        return comparison
    
    def _find_common_metrics(self, results: List[DeterminismValidationResult]) -> Dict[str, Any]:
        """Find metrics that appear in all results and compare their stability."""
        if not results:
            return {}
        
        # Find intersection of all metric names
        metric_sets = [set(result.metric_stats.keys()) for result in results]
        common_metrics = set.intersection(*metric_sets) if metric_sets else set()
        
        comparison = {}
        for metric_name in sorted(common_metrics):
            metric_comparison = {
                "cross_experiment_means": [],
                "cross_experiment_stds": [],
                "cross_experiment_cvs": []
            }
            
            for result in results:
                stats = result.metric_stats[metric_name]
                metric_comparison["cross_experiment_means"].append(stats["mean"])
                metric_comparison["cross_experiment_stds"].append(stats["std"])
                metric_comparison["cross_experiment_cvs"].append(stats["coefficient_of_variation"])
            
            # Compute variance across experiments
            means = metric_comparison["cross_experiment_means"]
            if len(means) > 1:
                metric_comparison["cross_experiment_variance"] = statistics.variance(means)
            else:
                metric_comparison["cross_experiment_variance"] = 0.0
            
            comparison[metric_name] = metric_comparison
        
        return comparison
    
    def _summarize_failures(self, results: List[DeterminismValidationResult]) -> Dict[str, Any]:
        """Summarize failure patterns across results."""
        all_failures = []
        for result in results:
            all_failures.extend(result.failure_reasons)
        
        # Count failure types
        failure_counts = {}
        for failure in all_failures:
            failure_counts[failure] = failure_counts.get(failure, 0) + 1
        
        return {
            "total_failures": len(all_failures),
            "unique_failures": len(failure_counts),
            "failure_counts": failure_counts,
            "most_common_failures": sorted(
                failure_counts.items(), 
                key=lambda x: x[1], 
                reverse=True
            )[:5]
        }


def validate_experiment_determinism(
    experiment_function: Callable[[], Dict[str, float]],
    experiment_id: str,
    num_runs: int = 3,
    seed: int = 1337,
    key_metrics: Optional[List[str]] = None,
    artifact_dir: Union[str, Path] = "artifacts",
    config: Optional[Dict[str, Any]] = None
) -> DeterminismValidationResult:
    """Convenience function for validating experiment determinism.
    
    Args:
        experiment_function: Function returning dict of metrics
        experiment_id: Unique experiment identifier
        num_runs: Number of validation runs
        seed: Random seed for reproducibility
        key_metrics: Critical metrics requiring strict thresholds
        artifact_dir: Directory for saving results
        config: Additional configuration
        
    Returns:
        DeterminismValidationResult with complete analysis
        
    Example:
        def my_experiment():
            # Your experiment code here
            return {"accuracy": 0.85, "loss": 0.42}
        
        result = validate_experiment_determinism(
            my_experiment,
            "my_model_v1",
            num_runs=5,
            key_metrics=["accuracy"]
        )
        
        if result.passed_validation:
            print("✅ Experiment is deterministic!")
        else:
            print("❌ Determinism issues found:")
            for reason in result.failure_reasons:
                print(f"  - {reason}")
    """
    validator = DeterminismValidator(seed=seed, artifact_dir=artifact_dir)
    return validator.run_determinism_experiment(
        experiment_function=experiment_function,
        experiment_id=experiment_id,
        num_runs=num_runs,
        key_metrics=key_metrics,
        config=config
    )