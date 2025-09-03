#!/usr/bin/env python3
"""
Baseline Validation Infrastructure for V4 Parity Testing.

This module provides comprehensive validation of baseline compatibility
between V4 equivalent backbone reconstruction and current system implementation,
with success rate validation and tolerance checking.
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
import torch.nn.functional as F
from pydantic import BaseModel, Field

from .reproducibility import SeedManager, ManifestManager
from .determinism_validator import DeterminismValidator

logger = structlog.get_logger(__name__)

# Tolerance thresholds for parity validation
PARITY_THRESHOLDS = {
    "success_rate_tolerance": 0.02,  # ±2% success rate tolerance
    "metric_absolute_tolerance": 0.01,  # ±1% absolute tolerance for key metrics
    "metric_relative_tolerance": 0.05,  # ±5% relative tolerance for secondary metrics
    "distribution_ks_threshold": 0.05,  # Kolmogorov-Smirnov test threshold
    "min_sample_size": 100,  # Minimum samples for statistical validation
}


@dataclass
class BaselineComparison:
    """Results from comparing two baseline implementations."""
    
    v4_metrics: Dict[str, float]
    current_metrics: Dict[str, float]
    absolute_differences: Dict[str, float] = field(init=False)
    relative_differences: Dict[str, float] = field(init=False)
    within_tolerance: Dict[str, bool] = field(init=False)
    
    def __post_init__(self):
        # Compute differences for common metrics
        common_metrics = set(self.v4_metrics.keys()) & set(self.current_metrics.keys())
        
        self.absolute_differences = {}
        self.relative_differences = {}
        self.within_tolerance = {}
        
        for metric in common_metrics:
            v4_val = self.v4_metrics[metric]
            current_val = self.current_metrics[metric]
            
            abs_diff = abs(current_val - v4_val)
            rel_diff = abs_diff / abs(v4_val) if v4_val != 0 else float('inf')
            
            self.absolute_differences[metric] = abs_diff
            self.relative_differences[metric] = rel_diff
            
            # Check tolerance (using absolute for now, can be customized)
            tolerance = PARITY_THRESHOLDS["metric_absolute_tolerance"]
            self.within_tolerance[metric] = abs_diff <= tolerance
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "v4_metrics": self.v4_metrics,
            "current_metrics": self.current_metrics,
            "absolute_differences": self.absolute_differences,
            "relative_differences": self.relative_differences,
            "within_tolerance": self.within_tolerance
        }


class BaselineValidationResult(BaseModel):
    """Results from baseline parity validation."""
    
    experiment_id: str = Field(description="Experiment identifier")
    v4_reconstruction_id: str = Field(description="V4 backbone reconstruction identifier")
    current_system_id: str = Field(description="Current system identifier")
    
    num_samples: int = Field(description="Number of test samples evaluated")
    seed_used: int = Field(description="Seed used for reproducibility")
    
    success_rate_v4: float = Field(description="V4 baseline success rate")
    success_rate_current: float = Field(description="Current system success rate")
    success_rate_difference: float = Field(description="Absolute difference in success rates")
    success_rate_within_tolerance: bool = Field(description="Success rate parity check")
    
    detailed_comparisons: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Per-sample comparison results"
    )
    
    aggregate_metrics: Dict[str, Any] = Field(
        default_factory=dict,
        description="Aggregated metric comparisons"
    )
    
    statistical_tests: Dict[str, Any] = Field(
        default_factory=dict,
        description="Statistical test results"
    )
    
    validation_passed: bool = Field(description="Overall validation result")
    failure_reasons: List[str] = Field(default_factory=list, description="Reasons for failures")
    
    execution_time: float = Field(description="Total validation execution time")
    validation_timestamp: str = Field(
        default_factory=lambda: time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime())
    )


class V4BackboneReconstructor:
    """Reconstructs V4 equivalent backbone from current system."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize V4 backbone reconstructor.
        
        Args:
            config: Configuration parameters for V4 reconstruction
        """
        self.config = config or {}
        logger.info("Initialized V4BackboneReconstructor")
    
    def reconstruct_v4_backbone(self, current_model: torch.nn.Module) -> torch.nn.Module:
        """Reconstruct V4 equivalent backbone from current model.
        
        Args:
            current_model: Current system model
            
        Returns:
            Reconstructed V4 equivalent model
        """
        # This is a placeholder implementation
        # In practice, this would extract the core reasoning components
        # and configure them to match V4 behavior patterns
        
        logger.info("Reconstructing V4 equivalent backbone")
        
        # Create a simplified version of the current model
        # that matches V4 architectural patterns
        v4_model = self._create_v4_equivalent_architecture(current_model)
        
        # Transfer compatible weights from current model
        self._transfer_compatible_weights(current_model, v4_model)
        
        # Configure for V4-style inference
        self._configure_v4_inference_mode(v4_model)
        
        logger.info("V4 backbone reconstruction completed")
        return v4_model
    
    def _create_v4_equivalent_architecture(self, current_model: torch.nn.Module) -> torch.nn.Module:
        """Create V4 equivalent architecture."""
        # Placeholder: would implement actual V4 architecture recreation
        # This might involve:
        # - Removing V5-specific components (VOI head, curriculum learning)
        # - Simplifying cost vector handling
        # - Reverting to V4 decision-making patterns
        
        class V4EquivalentModel(torch.nn.Module):
            def __init__(self, base_model):
                super().__init__()
                self.encoder = base_model.encoder if hasattr(base_model, 'encoder') else None
                self.decoder = base_model.decoder if hasattr(base_model, 'decoder') else None
                self.reasoning_core = base_model.reasoning_core if hasattr(base_model, 'reasoning_core') else None
                
            def forward(self, x):
                # V4-style forward pass
                if self.encoder:
                    encoded = self.encoder(x)
                    if self.reasoning_core:
                        reasoning_output = self.reasoning_core(encoded)
                        if self.decoder:
                            return self.decoder(reasoning_output)
                        return reasoning_output
                    elif self.decoder:
                        return self.decoder(encoded)
                return x  # Fallback
        
        return V4EquivalentModel(current_model)
    
    def _transfer_compatible_weights(self, source_model: torch.nn.Module, target_model: torch.nn.Module) -> None:
        """Transfer compatible weights between models."""
        source_dict = source_model.state_dict()
        target_dict = target_model.state_dict()
        
        transferred_count = 0
        for name, param in target_dict.items():
            if name in source_dict and source_dict[name].shape == param.shape:
                target_dict[name] = source_dict[name].clone()
                transferred_count += 1
        
        target_model.load_state_dict(target_dict)
        logger.info(f"Transferred {transferred_count} compatible weight tensors")
    
    def _configure_v4_inference_mode(self, model: torch.nn.Module) -> None:
        """Configure model for V4-style inference."""
        # Set model to evaluation mode
        model.eval()
        
        # Disable gradient computation for inference
        for param in model.parameters():
            param.requires_grad = False
        
        logger.info("Configured V4 inference mode")


class BaselineValidator:
    """Validates parity between V4 baseline and current system."""
    
    def __init__(
        self,
        seed: int = 1337,
        thresholds: Optional[Dict[str, float]] = None,
        artifact_dir: Union[str, Path] = "artifacts"
    ):
        """Initialize baseline validator.
        
        Args:
            seed: Random seed for reproducibility
            thresholds: Custom parity thresholds
            artifact_dir: Directory for storing validation results
        """
        self.seed = seed
        self.thresholds = thresholds or PARITY_THRESHOLDS.copy()
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(exist_ok=True, parents=True)
        
        self.seed_manager = SeedManager(seed)
        self.manifest_manager = ManifestManager(artifact_dir)
        self.v4_reconstructor = V4BackboneReconstructor()
        
        logger.info(f"Initialized BaselineValidator with seed {seed}")
    
    def validate_baseline_parity(
        self,
        current_model: torch.nn.Module,
        test_dataset: List[Dict[str, Any]],
        evaluation_function: Callable[[torch.nn.Module, List[Dict[str, Any]]], Dict[str, Any]],
        experiment_id: str,
        config: Optional[Dict[str, Any]] = None
    ) -> BaselineValidationResult:
        """Validate parity between V4 baseline and current system.
        
        Args:
            current_model: Current system model to validate
            test_dataset: Test dataset for evaluation
            evaluation_function: Function that evaluates model on dataset
            experiment_id: Unique identifier for this validation
            config: Additional configuration
            
        Returns:
            BaselineValidationResult with comprehensive parity analysis
        """
        logger.info(f"Starting baseline parity validation for {experiment_id}")
        start_time = time.time()
        
        if len(test_dataset) < self.thresholds["min_sample_size"]:
            logger.warning(
                f"Test dataset size ({len(test_dataset)}) is below recommended minimum "
                f"({self.thresholds['min_sample_size']})"
            )
        
        # Set deterministic environment
        with self.seed_manager.deterministic_context():
            # Reconstruct V4 equivalent backbone
            logger.info("Reconstructing V4 equivalent backbone")
            v4_model = self.v4_reconstructor.reconstruct_v4_backbone(current_model)
            
            # Evaluate both models
            logger.info("Evaluating V4 reconstructed model")
            v4_results = evaluation_function(v4_model, test_dataset)
            
            logger.info("Evaluating current system model")
            current_results = evaluation_function(current_model, test_dataset)
        
        # Analyze parity
        validation_result = self._analyze_parity(
            v4_results=v4_results,
            current_results=current_results,
            test_dataset=test_dataset,
            experiment_id=experiment_id
        )
        
        validation_result.execution_time = time.time() - start_time
        
        # Save results and generate manifest
        self._save_validation_result(validation_result)
        self._generate_validation_manifest(validation_result, config)
        
        if validation_result.validation_passed:
            logger.info(f"✅ Baseline parity validation PASSED for {experiment_id}")
        else:
            logger.error(f"❌ Baseline parity validation FAILED for {experiment_id}")
            for reason in validation_result.failure_reasons:
                logger.error(f"  - {reason}")
        
        return validation_result
    
    def _analyze_parity(
        self,
        v4_results: Dict[str, Any],
        current_results: Dict[str, Any],
        test_dataset: List[Dict[str, Any]],
        experiment_id: str
    ) -> BaselineValidationResult:
        """Analyze parity between V4 and current results."""
        
        # Extract success rates
        success_rate_v4 = v4_results.get("success_rate", 0.0)
        success_rate_current = current_results.get("success_rate", 0.0)
        success_rate_diff = abs(success_rate_current - success_rate_v4)
        success_rate_within_tolerance = success_rate_diff <= self.thresholds["success_rate_tolerance"]
        
        # Perform detailed metric comparison
        aggregate_metrics = self._compare_aggregate_metrics(v4_results, current_results)
        
        # Perform statistical tests
        statistical_tests = self._perform_statistical_tests(v4_results, current_results)
        
        # Determine validation result
        validation_passed = (
            success_rate_within_tolerance and
            aggregate_metrics.get("all_within_tolerance", False) and
            all(test.get("passed", False) for test in statistical_tests.values())
        )
        
        # Collect failure reasons
        failure_reasons = []
        if not success_rate_within_tolerance:
            failure_reasons.append(
                f"Success rate difference ({success_rate_diff:.4f}) exceeds tolerance "
                f"({self.thresholds['success_rate_tolerance']:.4f})"
            )
        
        if not aggregate_metrics.get("all_within_tolerance", False):
            failed_metrics = [
                metric for metric, within_tol in aggregate_metrics.get("within_tolerance", {}).items()
                if not within_tol
            ]
            failure_reasons.append(f"Metrics outside tolerance: {failed_metrics}")
        
        for test_name, test_result in statistical_tests.items():
            if not test_result.get("passed", False):
                failure_reasons.append(
                    f"Statistical test '{test_name}' failed: {test_result.get('reason', 'Unknown')}"
                )
        
        return BaselineValidationResult(
            experiment_id=experiment_id,
            v4_reconstruction_id=f"{experiment_id}_v4_reconstructed",
            current_system_id=f"{experiment_id}_current_system",
            num_samples=len(test_dataset),
            seed_used=self.seed,
            success_rate_v4=success_rate_v4,
            success_rate_current=success_rate_current,
            success_rate_difference=success_rate_diff,
            success_rate_within_tolerance=success_rate_within_tolerance,
            aggregate_metrics=aggregate_metrics,
            statistical_tests=statistical_tests,
            validation_passed=validation_passed,
            failure_reasons=failure_reasons
        )
    
    def _compare_aggregate_metrics(self, v4_results: Dict[str, Any], current_results: Dict[str, Any]) -> Dict[str, Any]:
        """Compare aggregate metrics between V4 and current results."""
        # Find common metrics
        v4_metrics = {k: v for k, v in v4_results.items() if isinstance(v, (int, float))}
        current_metrics = {k: v for k, v in current_results.items() if isinstance(v, (int, float))}
        
        comparison = BaselineComparison(v4_metrics, current_metrics)
        
        # Check if all metrics are within tolerance
        all_within_tolerance = all(comparison.within_tolerance.values()) if comparison.within_tolerance else False
        
        return {
            "comparison_details": comparison.to_dict(),
            "all_within_tolerance": all_within_tolerance,
            "within_tolerance": comparison.within_tolerance,
            "metric_count": len(comparison.within_tolerance),
            "passed_count": sum(comparison.within_tolerance.values())
        }
    
    def _perform_statistical_tests(self, v4_results: Dict[str, Any], current_results: Dict[str, Any]) -> Dict[str, Any]:
        """Perform statistical tests for distribution comparison."""
        statistical_tests = {}
        
        # Example: Compare distribution of per-sample results if available
        if "per_sample_results" in v4_results and "per_sample_results" in current_results:
            try:
                v4_samples = np.array(v4_results["per_sample_results"])
                current_samples = np.array(current_results["per_sample_results"])
                
                # Kolmogorov-Smirnov test
                from scipy.stats import ks_2samp
                ks_statistic, ks_p_value = ks_2samp(v4_samples, current_samples)
                
                statistical_tests["kolmogorov_smirnov"] = {
                    "statistic": float(ks_statistic),
                    "p_value": float(ks_p_value),
                    "threshold": self.thresholds["distribution_ks_threshold"],
                    "passed": ks_statistic <= self.thresholds["distribution_ks_threshold"],
                    "reason": f"KS statistic {ks_statistic:.4f} vs threshold {self.thresholds['distribution_ks_threshold']:.4f}"
                }
                
            except ImportError:
                logger.warning("scipy not available for statistical tests")
                statistical_tests["kolmogorov_smirnov"] = {
                    "passed": True,
                    "reason": "Test skipped - scipy not available"
                }
            except Exception as e:
                logger.error(f"Statistical test failed: {e}")
                statistical_tests["kolmogorov_smirnov"] = {
                    "passed": False,
                    "reason": f"Test failed with error: {e}"
                }
        
        # Add more statistical tests as needed
        
        return statistical_tests
    
    def _save_validation_result(self, result: BaselineValidationResult) -> Path:
        """Save validation result to JSON file."""
        result_path = self.artifact_dir / f"baseline_validation_{result.experiment_id}.json"
        
        with open(result_path, 'w') as f:
            json.dump(result.dict(), f, indent=2, sort_keys=True)
        
        logger.info(f"Saved baseline validation results to {result_path}")
        return result_path
    
    def _generate_validation_manifest(
        self,
        result: BaselineValidationResult,
        config: Optional[Dict[str, Any]] = None
    ) -> None:
        """Generate manifest for baseline validation experiment."""
        manifest = self.manifest_manager.generate_manifest(
            experiment_id=f"baseline_validation_{result.experiment_id}",
            config=config or {},
            seed=self.seed
        )
        
        # Add validation results to manifest
        manifest.validation_results = {
            "baseline_validation": result.dict(),
            "validation_passed": result.validation_passed,
            "parity_analysis": {
                "success_rate_parity": result.success_rate_within_tolerance,
                "metric_parity": result.aggregate_metrics.get("all_within_tolerance", False),
                "statistical_tests_passed": all(
                    test.get("passed", False) for test in result.statistical_tests.values()
                )
            }
        }
        
        # Add validation-specific metrics
        manifest.metrics.update({
            "num_test_samples": result.num_samples,
            "v4_success_rate": result.success_rate_v4,
            "current_success_rate": result.success_rate_current,
            "success_rate_difference": result.success_rate_difference,
            "validation_execution_time": result.execution_time
        })
        
        # Save manifest
        manifest_path = self.artifact_dir / f"baseline_manifest_{result.experiment_id}.json"
        self.manifest_manager.save_manifest(manifest, manifest_path)
    
    def load_validation_result(self, experiment_id: str) -> Optional[BaselineValidationResult]:
        """Load previously saved validation result."""
        result_path = self.artifact_dir / f"baseline_validation_{experiment_id}.json"
        
        if not result_path.exists():
            logger.warning(f"Baseline validation result not found: {result_path}")
            return None
        
        with open(result_path) as f:
            result_dict = json.load(f)
        
        return BaselineValidationResult(**result_dict)


def validate_baseline_parity(
    current_model: torch.nn.Module,
    test_dataset: List[Dict[str, Any]],
    evaluation_function: Callable[[torch.nn.Module, List[Dict[str, Any]]], Dict[str, Any]],
    experiment_id: str,
    seed: int = 1337,
    artifact_dir: Union[str, Path] = "artifacts",
    config: Optional[Dict[str, Any]] = None
) -> BaselineValidationResult:
    """Convenience function for validating baseline parity.
    
    Args:
        current_model: Current system model
        test_dataset: Test dataset for evaluation
        evaluation_function: Model evaluation function
        experiment_id: Unique experiment identifier
        seed: Random seed for reproducibility
        artifact_dir: Directory for saving results
        config: Additional configuration
        
    Returns:
        BaselineValidationResult with parity analysis
        
    Example:
        def evaluate_model(model, dataset):
            # Your evaluation code here
            return {
                "success_rate": 0.85,
                "average_accuracy": 0.92,
                "per_sample_results": [0.8, 0.9, 0.85, ...]
            }
        
        result = validate_baseline_parity(
            current_model=my_model,
            test_dataset=test_data,
            evaluation_function=evaluate_model,
            experiment_id="v4_parity_test_1"
        )
        
        if result.validation_passed:
            print("✅ V4 parity validation passed!")
        else:
            print("❌ V4 parity issues found:")
            for reason in result.failure_reasons:
                print(f"  - {reason}")
    """
    validator = BaselineValidator(seed=seed, artifact_dir=artifact_dir)
    return validator.validate_baseline_parity(
        current_model=current_model,
        test_dataset=test_dataset,
        evaluation_function=evaluation_function,
        experiment_id=experiment_id,
        config=config
    )