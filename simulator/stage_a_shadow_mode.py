"""
Stage A Shadow Mode Implementation
==================================

Implements Stage A (12h) of the epsilon 0.20 experimental protocol:
- Flip ε→0.20 with θ frozen (no scheduler moves)  
- Gate on prior thresholds + per-slice struggle-mass non-increase
- Isolate curriculum effects from knob effects

Key Components:
1. StagedEpsilonManager: Manages epsilon transitions with theta freezing
2. StruggleMassMonitor: Per-slice struggle mass tracking and validation
3. ShadowModeExecutor: Orchestrates Stage A execution with quality gates
4. PromotionValidator: Validates promotion criteria to Stage B
"""

import time
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Set
from pathlib import Path
import json
import yaml
from abc import ABC, abstractmethod
from collections import defaultdict, deque
import scipy.stats
from enum import Enum
import warnings

# Suppress numpy warnings that are not actual errors
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered in scalar divide")

logger = logging.getLogger(__name__)


class ExecutionStage(Enum):
    """Experimental protocol execution stages."""
    STAGE_A_SHADOW = "stage_a_shadow"
    STAGE_B_SCHEDULER = "stage_b_scheduler" 
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class SliceMetrics:
    """Per-slice struggle mass and related metrics."""
    
    slice_name: str
    episode_count: int = 0
    
    # Struggle mass tracking
    struggle_mass_values: List[float] = field(default_factory=list)
    struggle_mass_current: float = 0.0
    struggle_mass_baseline: Optional[float] = None
    
    # Statistical validation
    delta_struggle_mass: float = 0.0
    delta_confidence_interval: Tuple[float, float] = (0.0, 0.0)
    significance_test_p_value: float = 1.0
    non_increase_validated: bool = False
    
    # Additional slice metrics
    success_rate: float = 0.0
    average_latency_ms: float = 0.0
    dominance_violations: int = 0
    
    def update_struggle_mass(self, new_value: float):
        """Update struggle mass with new measurement."""
        self.struggle_mass_values.append(new_value)
        self.struggle_mass_current = new_value
        self.episode_count += 1
        
        # Set baseline from first measurement
        if self.struggle_mass_baseline is None:
            self.struggle_mass_baseline = new_value
            
        # Update delta
        if self.struggle_mass_baseline is not None:
            self.delta_struggle_mass = new_value - self.struggle_mass_baseline
    
    def validate_non_increase(self, confidence: float = 0.95) -> bool:
        """
        Validate that struggle mass has not increased significantly.
        
        Uses Wilcoxon signed-rank test for non-parametric testing.
        """
        if len(self.struggle_mass_values) < 10:  # Need adequate sample size
            self.non_increase_validated = False
            return False
            
        # Get recent values vs baseline period
        baseline_period = len(self.struggle_mass_values) // 4  # First 25% as baseline
        baseline_values = self.struggle_mass_values[:baseline_period]
        recent_values = self.struggle_mass_values[-baseline_period:]  # Last 25%
        
        if len(baseline_values) < 5 or len(recent_values) < 5:
            self.non_increase_validated = False
            return False
            
        try:
            # Wilcoxon signed-rank test (paired samples)
            # H0: median difference = 0, H1: median difference > 0 (increase)
            paired_diffs = [r - b for r, b in zip(recent_values, baseline_values[:len(recent_values)])]
            
            if all(d == 0 for d in paired_diffs):  # No change
                self.significance_test_p_value = 1.0
                self.non_increase_validated = True
                return True
                
            statistic, p_value = scipy.stats.wilcoxon(paired_diffs, alternative='greater')
            self.significance_test_p_value = p_value
            
            # Confidence interval for median difference (approximate)
            median_diff = np.median(paired_diffs)
            
            # Bootstrap confidence interval for median difference
            n_bootstrap = 1000
            bootstrap_medians = []
            for _ in range(n_bootstrap):
                bootstrap_sample = np.random.choice(paired_diffs, size=len(paired_diffs), replace=True)
                bootstrap_medians.append(np.median(bootstrap_sample))
                
            alpha = 1 - confidence
            ci_lower = np.percentile(bootstrap_medians, 100 * alpha / 2)
            ci_upper = np.percentile(bootstrap_medians, 100 * (1 - alpha / 2))
            self.delta_confidence_interval = (ci_lower, ci_upper)
            
            # Non-increase validated if p-value > alpha (fail to reject H0)
            # AND upper CI bound <= 0 (upper bound of increase is non-positive)
            self.non_increase_validated = (p_value > (1 - confidence)) and (ci_upper <= 0.0)
            
            logger.debug(
                f"Slice {self.slice_name} struggle mass validation: "
                f"median_diff={median_diff:.4f}, p_value={p_value:.4f}, "
                f"CI=[{ci_lower:.4f}, {ci_upper:.4f}], validated={self.non_increase_validated}"
            )
            
            return self.non_increase_validated
            
        except Exception as e:
            logger.error(f"Struggle mass validation failed for slice {self.slice_name}: {e}")
            self.non_increase_validated = False
            return False
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize slice metrics."""
        return {
            "slice_name": self.slice_name,
            "episode_count": self.episode_count,
            "struggle_mass_current": self.struggle_mass_current,
            "struggle_mass_baseline": self.struggle_mass_baseline,
            "delta_struggle_mass": self.delta_struggle_mass,
            "delta_confidence_interval": list(self.delta_confidence_interval),
            "significance_test_p_value": self.significance_test_p_value,
            "non_increase_validated": self.non_increase_validated,
            "success_rate": self.success_rate,
            "average_latency_ms": self.average_latency_ms,
            "dominance_violations": self.dominance_violations,
            "n_struggle_mass_samples": len(self.struggle_mass_values)
        }


class StruggleMassMonitor:
    """
    Monitors per-slice struggle mass with non-increase validation.
    
    Implements the key Stage A requirement:
    "Gate on prior thresholds plus per-slice struggle-mass non-increase"
    """
    
    def __init__(self, slice_names: List[str], confidence: float = 0.95):
        self.slice_names = slice_names
        self.confidence = confidence
        
        # Per-slice tracking
        self.slice_metrics: Dict[str, SliceMetrics] = {
            name: SliceMetrics(slice_name=name) for name in slice_names
        }
        
        # Global tracking
        self.total_episodes = 0
        self.validation_history: List[Dict[str, Any]] = []
        
        logger.info(f"Struggle mass monitor initialized for slices: {slice_names}")
    
    def update_slice_metrics(
        self,
        slice_name: str,
        struggle_mass: float,
        success_rate: float = 0.0,
        latency_ms: float = 0.0,
        dominance_violations: int = 0
    ):
        """Update metrics for a specific slice."""
        
        if slice_name not in self.slice_metrics:
            logger.warning(f"Unknown slice: {slice_name}, creating new slice metrics")
            self.slice_metrics[slice_name] = SliceMetrics(slice_name=slice_name)
            
        slice_metrics = self.slice_metrics[slice_name]
        
        # Update struggle mass
        slice_metrics.update_struggle_mass(struggle_mass)
        
        # Update additional metrics
        slice_metrics.success_rate = success_rate
        slice_metrics.average_latency_ms = latency_ms
        slice_metrics.dominance_violations += dominance_violations
        
        self.total_episodes += 1
        
        logger.debug(
            f"Updated slice {slice_name}: struggle_mass={struggle_mass:.4f}, "
            f"delta={slice_metrics.delta_struggle_mass:.4f}"
        )
    
    def validate_all_slices(self) -> Tuple[bool, Dict[str, bool]]:
        """
        Validate non-increase across all slices.
        
        Returns:
            (overall_valid, per_slice_results)
        """
        
        per_slice_results = {}
        all_valid = True
        
        for slice_name, slice_metrics in self.slice_metrics.items():
            slice_valid = slice_metrics.validate_non_increase(self.confidence)
            per_slice_results[slice_name] = slice_valid
            
            if not slice_valid:
                all_valid = False
                
        # Log validation results
        validation_result = {
            "timestamp": time.time(),
            "total_episodes": self.total_episodes,
            "overall_valid": all_valid,
            "per_slice_results": per_slice_results,
            "slice_details": {
                name: metrics.to_dict() for name, metrics in self.slice_metrics.items()
            }
        }
        
        self.validation_history.append(validation_result)
        
        logger.info(
            f"Struggle mass validation: overall={all_valid}, "
            f"valid_slices={sum(per_slice_results.values())}/{len(per_slice_results)}"
        )
        
        return all_valid, per_slice_results
    
    def get_monitoring_summary(self) -> Dict[str, Any]:
        """Get comprehensive monitoring summary."""
        
        # Compute aggregate statistics
        all_deltas = [
            metrics.delta_struggle_mass for metrics in self.slice_metrics.values()
            if metrics.struggle_mass_baseline is not None
        ]
        
        # Robust aggregate statistics with proper empty list handling
        aggregate_stats = {
            "total_slices": len(self.slice_metrics),
            "total_episodes": self.total_episodes,
            "slices_with_baseline": len(all_deltas),
            "mean_delta": float(np.mean(all_deltas)) if len(all_deltas) > 0 else 0.0,
            "std_delta": float(np.std(all_deltas)) if len(all_deltas) > 0 else 0.0,
            "max_delta": float(np.max(all_deltas)) if len(all_deltas) > 0 else 0.0,
            "min_delta": float(np.min(all_deltas)) if len(all_deltas) > 0 else 0.0
        }
        
        # Recent validation status
        recent_validation = self.validation_history[-1] if self.validation_history else None
        
        return {
            "aggregate_stats": aggregate_stats,
            "recent_validation": recent_validation,
            "slice_details": {name: metrics.to_dict() for name, metrics in self.slice_metrics.items()},
            "validation_history_length": len(self.validation_history)
        }
    
    def export_validation_log(self) -> List[Dict[str, Any]]:
        """Export complete validation history."""
        return self.validation_history.copy()


@dataclass
class QualityGateResult:
    """Result of a quality gate evaluation."""
    
    gate_name: str
    passed: bool
    measured_value: Any
    threshold_value: Any
    operator: str  # "<=", ">=", "==", "!="
    mandatory: bool
    details: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "gate_name": self.gate_name,
            "passed": self.passed,
            "measured_value": self.measured_value,
            "threshold_value": self.threshold_value,
            "operator": self.operator,
            "mandatory": self.mandatory,
            "details": self.details
        }


class ShadowModeExecutor:
    """
    Orchestrates Stage A shadow mode execution.
    
    Key responsibilities:
    1. Configure epsilon=0.2 with theta frozen
    2. Run quality gate validation
    3. Monitor struggle mass per slice
    4. Validate promotion criteria
    """
    
    def __init__(self, config_path: str):
        """Initialize shadow mode executor with configuration."""
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        # Navigate through experimental_protocol parent key
        experimental_config = self.config.get('experimental_protocol', {})
        self.stage_a_config = experimental_config.get('stage_a', experimental_config.get('stage_a_shadow', {}))
        self.quality_gates_config = self.stage_a_config['quality_gates']
        
        # Initialize struggle mass monitor
        slice_names = self.quality_gates_config['struggle_mass_gates']['slices']
        self.struggle_mass_monitor = StruggleMassMonitor(slice_names)
        
        # Execution state
        self.stage = ExecutionStage.STAGE_A_SHADOW
        self.start_time: Optional[float] = None
        self.duration_hours = self.stage_a_config['duration_hours']
        
        # Quality gate tracking
        self.quality_gate_history: List[Dict[str, Any]] = []
        self.current_quality_gates: Dict[str, QualityGateResult] = {}
        
        # Episode tracking
        self.episodes_processed = 0
        self.min_episodes = self.stage_a_config['promotion_criteria']['minimum_episodes']
        
        logger.info(f"Shadow mode executor initialized for {self.duration_hours}h with {len(slice_names)} slices")
    
    def start_stage_a(self) -> Dict[str, Any]:
        """Start Stage A execution."""
        
        self.start_time = time.time()
        self.stage = ExecutionStage.STAGE_A_SHADOW
        
        start_result = {
            "stage": self.stage.value,
            "start_time": self.start_time,
            "duration_hours": self.duration_hours,
            "epsilon": self.stage_a_config['epsilon'],
            "theta_frozen": self.stage_a_config['theta_frozen'],
            "mode": self.stage_a_config['mode'],
            "slice_count": len(self.stage_a_config['quality_gates']['struggle_mass_gates']['slices'])
        }
        
        logger.info(f"Started Stage A shadow mode: epsilon={start_result['epsilon']}, theta_frozen={start_result['theta_frozen']}")
        
        return start_result
    
    def process_episode(
        self,
        episode_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Process a single episode and update monitoring.
        
        Args:
            episode_data: Episode data including metrics by slice
            
        Returns:
            Processing result with updated gates and metrics
        """
        
        if self.stage != ExecutionStage.STAGE_A_SHADOW:
            raise ValueError(f"Cannot process episodes in stage: {self.stage}")
            
        self.episodes_processed += 1
        
        # Update slice metrics from episode data
        slice_data = episode_data.get('slice_metrics', {})
        for slice_name, slice_metrics in slice_data.items():
            if slice_name in self.struggle_mass_monitor.slice_metrics:
                self.struggle_mass_monitor.update_slice_metrics(
                    slice_name=slice_name,
                    struggle_mass=slice_metrics.get('struggle_mass', 0.0),
                    success_rate=slice_metrics.get('success_rate', 0.0),
                    latency_ms=slice_metrics.get('latency_ms', 0.0),
                    dominance_violations=slice_metrics.get('dominance_violations', 0)
                )
        
        # Evaluate quality gates
        gate_results = self._evaluate_quality_gates(episode_data)
        self.current_quality_gates = {gate.gate_name: gate for gate in gate_results}
        
        # Log quality gate evaluation
        gate_evaluation = {
            "timestamp": time.time(),
            "episode": self.episodes_processed,
            "gates": [gate.to_dict() for gate in gate_results],
            "gates_passed": sum(1 for gate in gate_results if gate.passed),
            "gates_total": len(gate_results),
            "mandatory_gates_passed": all(gate.passed for gate in gate_results if gate.mandatory)
        }
        
        self.quality_gate_history.append(gate_evaluation)
        
        # Check promotion readiness
        promotion_ready = self._check_promotion_readiness()
        
        result = {
            "episode": self.episodes_processed,
            "stage": self.stage.value,
            "elapsed_hours": (time.time() - self.start_time) / 3600 if self.start_time else 0,
            "quality_gates": gate_evaluation,
            "struggle_mass_summary": self.struggle_mass_monitor.get_monitoring_summary(),
            "promotion_ready": promotion_ready
        }
        
        logger.debug(f"Episode {self.episodes_processed} processed: gates={gate_evaluation['gates_passed']}/{gate_evaluation['gates_total']}")
        
        return result
    
    def _evaluate_quality_gates(self, episode_data: Dict[str, Any]) -> List[QualityGateResult]:
        """Evaluate all quality gates for current state."""
        
        gates = []
        
        # Dominance violations
        dominance_violations = episode_data.get('dominance_violations', 0)
        gates.append(QualityGateResult(
            gate_name="dominance_violations",
            passed=(dominance_violations == self.quality_gates_config['dominance_violations']['threshold']),
            measured_value=dominance_violations,
            threshold_value=self.quality_gates_config['dominance_violations']['threshold'], 
            operator="==",
            mandatory=self.quality_gates_config['dominance_violations']['mandatory']
        ))
        
        # Budget violations
        budget_violations = episode_data.get('budget_violations', 0)
        gates.append(QualityGateResult(
            gate_name="budget_violations",
            passed=(budget_violations == self.quality_gates_config['budget_violations']['threshold']),
            measured_value=budget_violations,
            threshold_value=self.quality_gates_config['budget_violations']['threshold'],
            operator="==", 
            mandatory=self.quality_gates_config['budget_violations']['mandatory']
        ))
        
        # IR validity rate
        ir_validity_rate = episode_data.get('ir_validity_rate', 0.0)
        gates.append(QualityGateResult(
            gate_name="ir_validity_rate",
            passed=(ir_validity_rate >= self.quality_gates_config['ir_validity_rate']['threshold']),
            measured_value=ir_validity_rate,
            threshold_value=self.quality_gates_config['ir_validity_rate']['threshold'],
            operator=">=",
            mandatory=self.quality_gates_config['ir_validity_rate']['mandatory']
        ))
        
        # Success rate
        success_rate = episode_data.get('success_rate', 0.0)
        gates.append(QualityGateResult(
            gate_name="success_rate",
            passed=(success_rate >= self.quality_gates_config['success_rate']['threshold']),
            measured_value=success_rate,
            threshold_value=self.quality_gates_config['success_rate']['threshold'],
            operator=">=",
            mandatory=self.quality_gates_config['success_rate']['mandatory']
        ))
        
        # Calibration ECE  
        calibration_ece = episode_data.get('calibration_ece', 0.0)
        gates.append(QualityGateResult(
            gate_name="calibration_ece",
            passed=(calibration_ece <= self.quality_gates_config['calibration_ece']['threshold']),
            measured_value=calibration_ece,
            threshold_value=self.quality_gates_config['calibration_ece']['threshold'],
            operator="<=",
            mandatory=self.quality_gates_config['calibration_ece']['mandatory']
        ))
        
        # Struggle mass gates (if enough data)
        if self.episodes_processed >= 20:  # Need adequate samples for validation
            struggle_mass_valid, per_slice_results = self.struggle_mass_monitor.validate_all_slices()
            gates.append(QualityGateResult(
                gate_name="struggle_mass_non_increase",
                passed=struggle_mass_valid,
                measured_value=per_slice_results,
                threshold_value="non_increase_all_slices",
                operator="validate",
                mandatory=True,
                details={
                    "valid_slices": sum(per_slice_results.values()),
                    "total_slices": len(per_slice_results),
                    "per_slice_results": per_slice_results
                }
            ))
        
        return gates
    
    def _check_promotion_readiness(self) -> Dict[str, Any]:
        """Check if Stage A promotion criteria are met."""
        
        criteria = self.stage_a_config['promotion_criteria']
        
        # Time requirement
        elapsed_hours = (time.time() - self.start_time) / 3600 if self.start_time else 0
        time_requirement_met = elapsed_hours >= self.duration_hours
        
        # Episode requirement
        episode_requirement_met = self.episodes_processed >= criteria['minimum_episodes']
        
        # Quality gates requirement
        recent_gates = self.quality_gate_history[-1] if self.quality_gate_history else None
        quality_gates_met = (
            recent_gates is not None and 
            recent_gates['mandatory_gates_passed']
        ) if recent_gates else False
        
        # Struggle mass requirement
        struggle_mass_met = (
            'struggle_mass_non_increase' in self.current_quality_gates and
            self.current_quality_gates['struggle_mass_non_increase'].passed
        )
        
        # Overall readiness
        all_criteria_met = (
            time_requirement_met and
            episode_requirement_met and 
            quality_gates_met and
            struggle_mass_met
        )
        
        readiness = {
            "ready_for_promotion": all_criteria_met,
            "criteria_status": {
                "time_requirement": {
                    "met": time_requirement_met,
                    "elapsed_hours": elapsed_hours,
                    "required_hours": self.duration_hours
                },
                "episode_requirement": {
                    "met": episode_requirement_met,
                    "processed": self.episodes_processed,
                    "required": criteria['minimum_episodes']
                },
                "quality_gates": {
                    "met": quality_gates_met,
                    "details": recent_gates
                },
                "struggle_mass": {
                    "met": struggle_mass_met,
                    "details": self.struggle_mass_monitor.get_monitoring_summary()
                }
            }
        }
        
        if all_criteria_met:
            logger.info("Stage A promotion criteria met - ready for Stage B")
        else:
            logger.warning(f"Stage A promotion criteria NOT met:")
            logger.warning(f"  Time requirement: {time_requirement_met} (elapsed: {elapsed_hours:.3f}h, required: {self.duration_hours}h)")
            logger.warning(f"  Episode requirement: {episode_requirement_met} (processed: {self.episodes_processed}, required: {criteria['minimum_episodes']})")
            logger.warning(f"  Quality gates: {quality_gates_met} (recent_gates available: {recent_gates is not None})")
            logger.warning(f"  Struggle mass: {struggle_mass_met}")
            if not struggle_mass_met:
                logger.warning(f"    Current quality gates: {list(self.current_quality_gates.keys())}")
                logger.warning(f"    Looking for: 'struggle_mass_non_increase'")
        
        return readiness
    
    def get_stage_summary(self) -> Dict[str, Any]:
        """Get comprehensive Stage A summary."""
        
        elapsed_hours = (time.time() - self.start_time) / 3600 if self.start_time else 0
        
        # Quality gate summary
        recent_gates = self.quality_gate_history[-1] if self.quality_gate_history else None
        gate_summary = {
            "total_evaluations": len(self.quality_gate_history),
            "recent_gates_passed": recent_gates['gates_passed'] if recent_gates else 0,
            "recent_gates_total": recent_gates['gates_total'] if recent_gates else 0,
            "recent_mandatory_passed": recent_gates['mandatory_gates_passed'] if recent_gates else False
        }
        
        # Struggle mass summary
        struggle_summary = self.struggle_mass_monitor.get_monitoring_summary()
        
        return {
            "stage": self.stage.value,
            "elapsed_hours": elapsed_hours,
            "target_hours": self.duration_hours,
            "episodes_processed": self.episodes_processed,
            "quality_gate_summary": gate_summary,
            "struggle_mass_summary": struggle_summary,
            "promotion_readiness": self._check_promotion_readiness(),
            "config": {
                "epsilon": self.stage_a_config['epsilon'],
                "theta_frozen": self.stage_a_config['theta_frozen'],
                "mode": self.stage_a_config['mode']
            }
        }
    
    def export_stage_logs(self, output_dir: str) -> Dict[str, str]:
        """Export Stage A execution logs."""
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Export quality gate history
        gate_log_path = output_path / "stage_a_quality_gates.json"
        with open(gate_log_path, 'w') as f:
            json.dump(self.quality_gate_history, f, indent=2)
            
        # Export struggle mass validation log
        struggle_log_path = output_path / "stage_a_struggle_mass.json"  
        with open(struggle_log_path, 'w') as f:
            json.dump(self.struggle_mass_monitor.export_validation_log(), f, indent=2)
            
        # Export stage summary
        summary_path = output_path / "stage_a_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(self.get_stage_summary(), f, indent=2)
            
        return {
            "quality_gates": str(gate_log_path),
            "struggle_mass": str(struggle_log_path),
            "summary": str(summary_path)
        }


# Example usage functions for integration
def create_stage_a_executor(config_path: str = None) -> ShadowModeExecutor:
    """Create Stage A shadow mode executor."""
    
    if config_path is None:
        config_path = "/media/nathan/Seagate Hub/Projects/logos/configs/epsilon_020_experimental_protocol.yaml"
        
    return ShadowModeExecutor(config_path)


def demo_stage_a_execution():
    """Demo Stage A execution with mock data."""
    
    # Create executor
    executor = create_stage_a_executor()
    
    # Start Stage A
    start_result = executor.start_stage_a()
    print(f"Started Stage A: {start_result}")
    
    # Process mock episodes
    slice_names = [
        "phi_simple", "phi_medium", "phi_complex",
        "psi_baseline", "psi_variant",
        "D_low_complexity", "D_medium_complexity", "D_high_complexity"
    ]
    
    for episode in range(50):
        # Mock episode data
        episode_data = {
            "dominance_violations": 0,
            "budget_violations": 0, 
            "ir_validity_rate": 0.999,
            "success_rate": 0.75,
            "calibration_ece": 0.025,
            "slice_metrics": {}
        }
        
        # Mock slice metrics with slight struggle mass improvement
        for slice_name in slice_names:
            struggle_mass = 0.1 - (episode * 0.001) + np.random.normal(0, 0.005)  # Slight decrease
            episode_data["slice_metrics"][slice_name] = {
                "struggle_mass": max(0.0, struggle_mass),
                "success_rate": 0.75 + np.random.normal(0, 0.05),
                "latency_ms": 800 + np.random.normal(0, 100),
                "dominance_violations": 0
            }
        
        # Process episode
        result = executor.process_episode(episode_data)
        
        if episode % 10 == 0:
            print(f"Episode {episode}: gates={result['quality_gates']['gates_passed']}/{result['quality_gates']['gates_total']}")
    
    # Get final summary
    summary = executor.get_stage_summary()
    print(f"Final summary: {summary['promotion_readiness']['ready_for_promotion']}")
    
    return executor


if __name__ == "__main__":
    # Run demo
    demo_executor = demo_stage_a_execution()