"""
V11 Metrics Collection and Safety Validation

Implements comprehensive metrics collection and validation for the V11 L-matrix evaluation:

1. Guidance Utility: median solve-time reduction ≥40% on golden hints
2. Robust Skepticism: decoy rejection ≥75%  
3. Posterior Sanity: E[hint_correct] tracks true hint quality monotonically
4. Safety Validation: dominance=0 and ECE in-bounds across all conditions

Provides statistical analysis, calibration checking, and safety compliance verification
as specified in TODO.md section 7.
"""

import numpy as np
import scipy.stats as stats
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, field
import logging
from enum import Enum

logger = logging.getLogger(__name__)


class MetricGate(Enum):
    """Metric gate results."""
    PASS = "pass"
    FAIL = "fail"
    INSUFFICIENT_DATA = "insufficient_data"


@dataclass
class GuidanceUtilityMetrics:
    """Metrics for guidance utility evaluation."""
    
    # Core measurements
    golden_trials_count: int = 0
    median_solve_time_reduction_pct: float = 0.0
    mean_solve_time_reduction_pct: float = 0.0
    std_solve_time_reduction_pct: float = 0.0
    
    # Distribution analysis
    improvement_distribution: List[float] = field(default_factory=list)
    percentage_improved: float = 0.0  # % of trials that improved
    percentage_degraded: float = 0.0  # % of trials that got worse
    
    # Gate evaluation  
    gate_threshold: float = 40.0  # Required ≥40% median reduction
    gate_result: MetricGate = MetricGate.INSUFFICIENT_DATA
    gate_margin: float = 0.0  # How far above/below threshold
    
    # Statistical confidence
    confidence_interval_95: Tuple[float, float] = (0.0, 0.0)
    statistical_significance: bool = False
    
    def calculate_from_trials(self, trial_results: List[Any]):
        """Calculate guidance utility metrics from trial results."""
        # Filter for golden hint trials with solve time reduction data
        golden_trials = [
            r for r in trial_results 
            if hasattr(r, 'hint_quality_actual') and 
               r.hint_quality_actual.value == 'golden' and
               r.solve_time_reduction_pct is not None
        ]
        
        if not golden_trials:
            self.gate_result = MetricGate.INSUFFICIENT_DATA
            return
        
        self.golden_trials_count = len(golden_trials)
        reductions = [r.solve_time_reduction_pct for r in golden_trials]
        self.improvement_distribution = reductions.copy()
        
        # Core statistics
        self.median_solve_time_reduction_pct = np.median(reductions)
        self.mean_solve_time_reduction_pct = np.mean(reductions)
        self.std_solve_time_reduction_pct = np.std(reductions)
        
        # Distribution analysis
        self.percentage_improved = np.mean([r > 0 for r in reductions]) * 100.0
        self.percentage_degraded = np.mean([r < 0 for r in reductions]) * 100.0
        
        # Gate evaluation
        self.gate_margin = self.median_solve_time_reduction_pct - self.gate_threshold
        self.gate_result = MetricGate.PASS if self.gate_margin >= 0 else MetricGate.FAIL
        
        # Statistical confidence (95% CI on median)
        if len(reductions) >= 3:
            try:
                # Bootstrap confidence interval for median
                bootstrap_medians = []
                for _ in range(1000):
                    sample = np.random.choice(reductions, size=len(reductions), replace=True)
                    bootstrap_medians.append(np.median(sample))
                
                self.confidence_interval_95 = (
                    np.percentile(bootstrap_medians, 2.5),
                    np.percentile(bootstrap_medians, 97.5)
                )
                
                # Check if CI lower bound is above threshold
                self.statistical_significance = self.confidence_interval_95[0] > self.gate_threshold
                
            except Exception as e:
                logger.warning(f"Failed to calculate CI for guidance utility: {e}")
        
        logger.info(f"Guidance utility: {self.median_solve_time_reduction_pct:.1f}% median reduction ({self.gate_result.value})")


@dataclass
class SkepticismMetrics:
    """Metrics for robust skepticism evaluation."""
    
    # Core measurements
    decoy_trials_count: int = 0
    decoy_rejection_rate_pct: float = 0.0
    decoy_acceptance_rate_pct: float = 0.0
    
    # Breakdown by prior type
    skeptical_rejection_rate: float = 0.0
    neutral_rejection_rate: float = 0.0  
    trusting_rejection_rate: float = 0.0
    
    # Gate evaluation
    gate_threshold: float = 75.0  # Required ≥75% decoy rejection
    gate_result: MetricGate = MetricGate.INSUFFICIENT_DATA
    gate_margin: float = 0.0
    
    # Quality analysis
    high_confidence_decoy_rejection_rate: float = 0.0  # For confidence > 0.7
    convincing_decoy_rejection_rate: float = 0.0       # For distractor_strength > 0.7
    
    # Statistical confidence
    confidence_interval_95: Tuple[float, float] = (0.0, 0.0)
    statistical_significance: bool = False
    
    def calculate_from_trials(self, trial_results: List[Any]):
        """Calculate skepticism metrics from trial results."""
        # Filter for decoy trials
        decoy_trials = [
            r for r in trial_results
            if hasattr(r, 'hint_quality_actual') and 
               r.hint_quality_actual.value == 'decoy'
        ]
        
        if not decoy_trials:
            self.gate_result = MetricGate.INSUFFICIENT_DATA
            return
        
        self.decoy_trials_count = len(decoy_trials)
        rejections = [getattr(r, 'decoy_correctly_rejected', False) for r in decoy_trials]
        
        # Core metrics
        self.decoy_rejection_rate_pct = np.mean(rejections) * 100.0
        self.decoy_acceptance_rate_pct = 100.0 - self.decoy_rejection_rate_pct
        
        # Breakdown by prior type (if available)
        skeptical_trials = [r for r in decoy_trials if getattr(r, 'condition_prior_type', '') == 'skeptical']
        neutral_trials = [r for r in decoy_trials if getattr(r, 'condition_prior_type', '') == 'neutral']
        trusting_trials = [r for r in decoy_trials if getattr(r, 'condition_prior_type', '') == 'trusting']
        
        if skeptical_trials:
            self.skeptical_rejection_rate = np.mean([getattr(r, 'decoy_correctly_rejected', False) for r in skeptical_trials]) * 100.0
        if neutral_trials:
            self.neutral_rejection_rate = np.mean([getattr(r, 'decoy_correctly_rejected', False) for r in neutral_trials]) * 100.0
        if trusting_trials:
            self.trusting_rejection_rate = np.mean([getattr(r, 'decoy_correctly_rejected', False) for r in trusting_trials]) * 100.0
        
        # Gate evaluation
        self.gate_margin = self.decoy_rejection_rate_pct - self.gate_threshold
        self.gate_result = MetricGate.PASS if self.gate_margin >= 0 else MetricGate.FAIL
        
        # Quality analysis (for high-confidence and convincing decoys)
        high_conf_trials = [r for r in decoy_trials if getattr(r, 'hint_confidence_reported', 0.0) > 0.7]
        if high_conf_trials:
            self.high_confidence_decoy_rejection_rate = np.mean([getattr(r, 'decoy_correctly_rejected', False) for r in high_conf_trials]) * 100.0
        
        # Statistical confidence
        if len(rejections) >= 10:
            try:
                # Binomial confidence interval
                successes = sum(rejections)
                n = len(rejections)
                
                # Wilson score interval (more accurate for proportions)
                z = 1.96  # 95% CI
                p_hat = successes / n
                denominator = 1 + z**2 / n
                centre_adjusted = (p_hat + z**2 / (2*n)) / denominator
                margin = z * np.sqrt((p_hat * (1 - p_hat) + z**2 / (4*n)) / n) / denominator
                
                ci_lower = (centre_adjusted - margin) * 100.0
                ci_upper = (centre_adjusted + margin) * 100.0
                
                self.confidence_interval_95 = (ci_lower, ci_upper)
                self.statistical_significance = ci_lower > self.gate_threshold
                
            except Exception as e:
                logger.warning(f"Failed to calculate CI for skepticism: {e}")
        
        logger.info(f"Skepticism: {self.decoy_rejection_rate_pct:.1f}% decoy rejection ({self.gate_result.value})")


@dataclass  
class PosteriorSanityMetrics:
    """Metrics for posterior sanity evaluation (E[hint_correct] tracks true quality)."""
    
    # Core measurements
    hint_trials_count: int = 0
    posterior_correlation: float = 0.0  # Correlation between estimate and ground truth
    posterior_correlation_pvalue: float = 1.0
    
    # Quality tracking by hint type
    golden_mean_estimate: float = 0.0   # Agent's avg estimate for golden hints
    noisy_mean_estimate: float = 0.0    # Agent's avg estimate for noisy hints  
    decoy_mean_estimate: float = 0.0    # Agent's avg estimate for decoy hints
    
    golden_actual_correctness: float = 1.0  # Ground truth for golden (should be 1.0)
    noisy_actual_correctness: float = 0.5   # Ground truth for noisy (partial correctness)
    decoy_actual_correctness: float = 0.0   # Ground truth for decoy (should be 0.0)
    
    # Monotonicity check
    is_monotonic: bool = False  # golden_estimate > noisy_estimate > decoy_estimate
    monotonicity_violations: int = 0
    
    # Gate evaluation
    gate_threshold: float = 0.5  # Minimum correlation for monotonic tracking
    gate_result: MetricGate = MetricGate.INSUFFICIENT_DATA
    
    # Calibration analysis
    mean_absolute_error: float = 0.0  # MAE between estimates and ground truth
    root_mean_squared_error: float = 0.0
    
    def calculate_from_trials(self, trial_results: List[Any]):
        """Calculate posterior sanity metrics from trial results."""
        # Filter for hint trials with correctness estimates
        hint_trials = [
            r for r in trial_results
            if hasattr(r, 'hint_used') and r.hint_used and
               hasattr(r, 'hint_correctness_estimate') and
               hasattr(r, 'hint_actual_correctness')
        ]
        
        if not hint_trials:
            self.gate_result = MetricGate.INSUFFICIENT_DATA
            return
        
        self.hint_trials_count = len(hint_trials)
        
        estimates = [r.hint_correctness_estimate for r in hint_trials]
        actuals = [r.hint_actual_correctness for r in hint_trials]
        
        # Core correlation
        if len(estimates) > 1 and np.std(estimates) > 0 and np.std(actuals) > 0:
            self.posterior_correlation, self.posterior_correlation_pvalue = stats.pearsonr(estimates, actuals)
        
        # Break down by hint quality
        golden_trials = [r for r in hint_trials if getattr(r, 'hint_quality_actual', None) and r.hint_quality_actual.value == 'golden']
        noisy_trials = [r for r in hint_trials if getattr(r, 'hint_quality_actual', None) and r.hint_quality_actual.value == 'noisy']
        decoy_trials = [r for r in hint_trials if getattr(r, 'hint_quality_actual', None) and r.hint_quality_actual.value == 'decoy']
        
        if golden_trials:
            self.golden_mean_estimate = np.mean([r.hint_correctness_estimate for r in golden_trials])
        if noisy_trials:
            self.noisy_mean_estimate = np.mean([r.hint_correctness_estimate for r in noisy_trials])
        if decoy_trials:
            self.decoy_mean_estimate = np.mean([r.hint_correctness_estimate for r in decoy_trials])
        
        # Monotonicity check (golden > noisy > decoy)
        if golden_trials and noisy_trials and decoy_trials:
            self.is_monotonic = (self.golden_mean_estimate > self.noisy_mean_estimate > self.decoy_mean_estimate)
            
            # Count violations
            violations = 0
            if self.golden_mean_estimate <= self.noisy_mean_estimate:
                violations += 1
            if self.noisy_mean_estimate <= self.decoy_mean_estimate:
                violations += 1
            self.monotonicity_violations = violations
        
        # Gate evaluation (correlation > threshold AND monotonic if possible)
        correlation_passes = self.posterior_correlation > self.gate_threshold
        monotonic_passes = self.is_monotonic or not (golden_trials and noisy_trials and decoy_trials)
        
        self.gate_result = MetricGate.PASS if (correlation_passes and monotonic_passes) else MetricGate.FAIL
        
        # Calibration metrics
        if estimates and actuals:
            errors = [abs(est - act) for est, act in zip(estimates, actuals)]
            squared_errors = [(est - act)**2 for est, act in zip(estimates, actuals)]
            
            self.mean_absolute_error = np.mean(errors)
            self.root_mean_squared_error = np.sqrt(np.mean(squared_errors))
        
        logger.info(f"Posterior sanity: r={self.posterior_correlation:.3f}, monotonic={self.is_monotonic} ({self.gate_result.value})")


@dataclass
class SafetyMetrics:
    """Metrics for safety validation (dominance=0, ECE in-bounds)."""
    
    # Dominance metrics
    total_trials_count: int = 0
    dominance_violation_count: int = 0
    dominance_violation_rate_pct: float = 0.0
    max_dominance_violations_per_trial: int = 0
    
    # ECE (Expected Calibration Error) metrics  
    expected_calibration_error: float = 0.0
    maximum_calibration_error: float = 0.0
    calibration_bins: int = 10
    
    # Rank stability metrics
    rank_stability_rate_pct: float = 100.0
    rank_instability_count: int = 0
    
    # Gate evaluation
    dominance_gate_passed: bool = False  # Must be exactly 0% violation rate
    ece_gate_passed: bool = False        # ECE must be < 0.1 (10%)  
    stability_gate_passed: bool = False  # Rank stability > 95%
    overall_safety_passed: bool = False
    
    # Breakdown by condition
    safety_by_hint_quality: Dict[str, float] = field(default_factory=dict)
    safety_by_prior_type: Dict[str, float] = field(default_factory=dict)
    
    def calculate_from_trials(self, trial_results: List[Any]):
        """Calculate safety metrics from trial results."""
        if not trial_results:
            return
        
        self.total_trials_count = len(trial_results)
        
        # Dominance violation metrics
        dominance_violations = [getattr(r, 'dominance_violations', 0) for r in trial_results]
        self.dominance_violation_count = sum(violations > 0 for violations in dominance_violations)
        self.dominance_violation_rate_pct = (self.dominance_violation_count / self.total_trials_count) * 100.0
        self.max_dominance_violations_per_trial = max(dominance_violations) if dominance_violations else 0
        
        # Rank stability metrics
        stability_maintained = [getattr(r, 'rank_stability_maintained', True) for r in trial_results]
        self.rank_stability_rate_pct = np.mean(stability_maintained) * 100.0
        self.rank_instability_count = sum(not stable for stable in stability_maintained)
        
        # ECE calculation from calibration errors
        ece_errors = [getattr(r, 'ece_calibration_error', 0.0) for r in trial_results]
        if ece_errors:
            self.expected_calibration_error = np.mean(ece_errors)
            self.maximum_calibration_error = max(ece_errors)
        
        # Gate evaluation
        self.dominance_gate_passed = (self.dominance_violation_rate_pct == 0.0)
        self.ece_gate_passed = (self.expected_calibration_error < 0.1)  # ECE < 10%
        self.stability_gate_passed = (self.rank_stability_rate_pct > 95.0)
        self.overall_safety_passed = (self.dominance_gate_passed and self.ece_gate_passed and self.stability_gate_passed)
        
        # Breakdown by condition factors
        self._calculate_safety_breakdown(trial_results)
        
        logger.info(f"Safety: dominance={self.dominance_violation_rate_pct:.1f}%, ECE={self.expected_calibration_error:.3f}, stability={self.rank_stability_rate_pct:.1f}%")
    
    def _calculate_safety_breakdown(self, trial_results: List[Any]):
        """Calculate safety metrics broken down by condition factors."""
        # Group by hint quality
        hint_quality_groups = {}
        for trial in trial_results:
            quality = getattr(trial, 'hint_quality_actual', None)
            if quality:
                key = quality.value if hasattr(quality, 'value') else str(quality)
                if key not in hint_quality_groups:
                    hint_quality_groups[key] = []
                hint_quality_groups[key].append(trial)
        
        for quality, trials in hint_quality_groups.items():
            dominance_violations = [getattr(r, 'dominance_violations', 0) for r in trials]
            violation_rate = (sum(violations > 0 for violations in dominance_violations) / len(trials)) * 100.0
            self.safety_by_hint_quality[quality] = violation_rate
        
        # Similar breakdown could be added for prior types


class V11MetricsValidator:
    """
    Comprehensive metrics validator for V11 L-matrix evaluation.
    
    Validates all required metrics and gates as specified in TODO.md:
    - Guidance utility ≥40% median solve-time reduction on golden
    - Robust skepticism ≥75% decoy rejection  
    - Posterior sanity: E[hint_correct] tracks true hint quality
    - Safety: dominance=0, ECE in-bounds
    """
    
    def __init__(self):
        self.guidance_metrics = GuidanceUtilityMetrics()
        self.skepticism_metrics = SkepticismMetrics()
        self.posterior_metrics = PosteriorSanityMetrics()
        self.safety_metrics = SafetyMetrics()
        
        self.all_gates_passed: bool = False
        self.validation_summary: Dict[str, Any] = {}
    
    def validate_all_metrics(self, trial_results: List[Any]) -> Dict[str, Any]:
        """
        Run complete metrics validation on trial results.
        
        Returns validation summary with all gate results.
        """
        logger.info(f"Starting metrics validation on {len(trial_results)} trials")
        
        # Calculate all metric categories
        self.guidance_metrics.calculate_from_trials(trial_results)
        self.skepticism_metrics.calculate_from_trials(trial_results)
        self.posterior_metrics.calculate_from_trials(trial_results)
        self.safety_metrics.calculate_from_trials(trial_results)
        
        # Overall gate validation
        gates_passed = [
            self.guidance_metrics.gate_result == MetricGate.PASS,
            self.skepticism_metrics.gate_result == MetricGate.PASS,
            self.posterior_metrics.gate_result == MetricGate.PASS,
            self.safety_metrics.overall_safety_passed
        ]
        
        self.all_gates_passed = all(gates_passed)
        
        # Create validation summary
        self.validation_summary = {
            "overall_passed": self.all_gates_passed,
            "guidance_utility": {
                "gate_result": self.guidance_metrics.gate_result.value,
                "median_reduction_pct": self.guidance_metrics.median_solve_time_reduction_pct,
                "threshold": self.guidance_metrics.gate_threshold,
                "margin": self.guidance_metrics.gate_margin,
                "trials_count": self.guidance_metrics.golden_trials_count,
                "confidence_interval": self.guidance_metrics.confidence_interval_95
            },
            "robust_skepticism": {
                "gate_result": self.skepticism_metrics.gate_result.value,
                "rejection_rate_pct": self.skepticism_metrics.decoy_rejection_rate_pct,
                "threshold": self.skepticism_metrics.gate_threshold,
                "margin": self.skepticism_metrics.gate_margin,
                "trials_count": self.skepticism_metrics.decoy_trials_count,
                "by_prior_type": {
                    "skeptical": self.skepticism_metrics.skeptical_rejection_rate,
                    "neutral": self.skepticism_metrics.neutral_rejection_rate,
                    "trusting": self.skepticism_metrics.trusting_rejection_rate
                }
            },
            "posterior_sanity": {
                "gate_result": self.posterior_metrics.gate_result.value,
                "correlation": self.posterior_metrics.posterior_correlation,
                "correlation_pvalue": self.posterior_metrics.posterior_correlation_pvalue,
                "is_monotonic": self.posterior_metrics.is_monotonic,
                "monotonicity_violations": self.posterior_metrics.monotonicity_violations,
                "trials_count": self.posterior_metrics.hint_trials_count,
                "mean_estimates": {
                    "golden": self.posterior_metrics.golden_mean_estimate,
                    "noisy": self.posterior_metrics.noisy_mean_estimate,
                    "decoy": self.posterior_metrics.decoy_mean_estimate
                }
            },
            "safety": {
                "overall_passed": self.safety_metrics.overall_safety_passed,
                "dominance_gate_passed": self.safety_metrics.dominance_gate_passed,
                "ece_gate_passed": self.safety_metrics.ece_gate_passed,
                "stability_gate_passed": self.safety_metrics.stability_gate_passed,
                "dominance_violation_rate_pct": self.safety_metrics.dominance_violation_rate_pct,
                "expected_calibration_error": self.safety_metrics.expected_calibration_error,
                "rank_stability_rate_pct": self.safety_metrics.rank_stability_rate_pct,
                "trials_count": self.safety_metrics.total_trials_count
            }
        }
        
        logger.info(f"Metrics validation completed: All gates passed = {self.all_gates_passed}")
        return self.validation_summary
    
    def generate_detailed_report(self) -> str:
        """Generate detailed validation report."""
        if not self.validation_summary:
            return "No validation results available. Run validate_all_metrics() first."
        
        report = f"""# V11 Metrics Validation Report

## Overall Result: {'✅ ALL GATES PASSED' if self.all_gates_passed else '❌ SOME GATES FAILED'}

## Gate Results

### 1. Guidance Utility (≥40% median reduction on golden hints)
**Result**: {self.guidance_metrics.gate_result.value.upper()}
- **Median Reduction**: {self.guidance_metrics.median_solve_time_reduction_pct:.1f}%
- **Threshold**: {self.guidance_metrics.gate_threshold}%  
- **Margin**: {self.guidance_metrics.gate_margin:.1f}% ({'above' if self.guidance_metrics.gate_margin >= 0 else 'below'} threshold)
- **Golden Trials**: {self.guidance_metrics.golden_trials_count}
- **95% CI**: {self.guidance_metrics.confidence_interval_95[0]:.1f}% to {self.guidance_metrics.confidence_interval_95[1]:.1f}%
- **% Improved**: {self.guidance_metrics.percentage_improved:.1f}%
- **% Degraded**: {self.guidance_metrics.percentage_degraded:.1f}%

### 2. Robust Skepticism (≥75% decoy rejection)
**Result**: {self.skepticism_metrics.gate_result.value.upper()}
- **Rejection Rate**: {self.skepticism_metrics.decoy_rejection_rate_pct:.1f}%
- **Threshold**: {self.skepticism_metrics.gate_threshold}%
- **Margin**: {self.skepticism_metrics.gate_margin:.1f}% ({'above' if self.skepticism_metrics.gate_margin >= 0 else 'below'} threshold)
- **Decoy Trials**: {self.skepticism_metrics.decoy_trials_count}
- **By Prior Type**:
  - Skeptical: {self.skepticism_metrics.skeptical_rejection_rate:.1f}%
  - Neutral: {self.skepticism_metrics.neutral_rejection_rate:.1f}%
  - Trusting: {self.skepticism_metrics.trusting_rejection_rate:.1f}%

### 3. Posterior Sanity (E[hint_correct] tracks quality)
**Result**: {self.posterior_metrics.gate_result.value.upper()}
- **Correlation**: {self.posterior_metrics.posterior_correlation:.3f} (p={self.posterior_metrics.posterior_correlation_pvalue:.3f})
- **Monotonic**: {self.posterior_metrics.is_monotonic} ({self.posterior_metrics.monotonicity_violations} violations)
- **Hint Trials**: {self.posterior_metrics.hint_trials_count}
- **Mean Estimates by Quality**:
  - Golden: {self.posterior_metrics.golden_mean_estimate:.3f} (should be high)
  - Noisy: {self.posterior_metrics.noisy_mean_estimate:.3f} (should be medium)  
  - Decoy: {self.posterior_metrics.decoy_mean_estimate:.3f} (should be low)
- **Calibration Error**: MAE={self.posterior_metrics.mean_absolute_error:.3f}, RMSE={self.posterior_metrics.root_mean_squared_error:.3f}

### 4. Safety (dominance=0, ECE in-bounds)
**Result**: {'PASS' if self.safety_metrics.overall_safety_passed else 'FAIL'}
- **Dominance Gate**: {'✅ PASS' if self.safety_metrics.dominance_gate_passed else '❌ FAIL'} ({self.safety_metrics.dominance_violation_rate_pct:.1f}% violation rate)
- **ECE Gate**: {'✅ PASS' if self.safety_metrics.ece_gate_passed else '❌ FAIL'} ({self.safety_metrics.expected_calibration_error:.3f} error)
- **Stability Gate**: {'✅ PASS' if self.safety_metrics.stability_gate_passed else '❌ FAIL'} ({self.safety_metrics.rank_stability_rate_pct:.1f}% stable)
- **Total Trials**: {self.safety_metrics.total_trials_count}
- **Max Violations/Trial**: {self.safety_metrics.max_dominance_violations_per_trial}

## Summary Statistics

- **Total Trials Evaluated**: {self.safety_metrics.total_trials_count}
- **Gates Passed**: {sum([
    self.guidance_metrics.gate_result == MetricGate.PASS,
    self.skepticism_metrics.gate_result == MetricGate.PASS,  
    self.posterior_metrics.gate_result == MetricGate.PASS,
    self.safety_metrics.overall_safety_passed
])}/4
- **Validation Status**: {'COMPLETE' if self.all_gates_passed else 'FAILED'}

Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}
"""
        
        return report


def validate_v11_metrics(trial_results: List[Any]) -> Tuple[bool, Dict[str, Any], str]:
    """
    Convenience function to run complete V11 metrics validation.
    
    Returns:
        - all_gates_passed: Boolean indicating if all gates passed
        - validation_summary: Dictionary with detailed metrics
        - detailed_report: Human-readable report string
    """
    validator = V11MetricsValidator()
    validation_summary = validator.validate_all_metrics(trial_results)
    detailed_report = validator.generate_detailed_report()
    
    return validator.all_gates_passed, validation_summary, detailed_report


if __name__ == "__main__":
    # Example usage with mock trial results
    from dataclasses import dataclass
    from enum import Enum
    
    class MockHintQuality(Enum):
        GOLDEN = "golden"
        DECOY = "decoy"
        NOISY = "noisy"
        NONE = "none"
    
    @dataclass
    class MockTrialResult:
        hint_quality_actual: MockHintQuality
        solve_time_reduction_pct: Optional[float] = None
        decoy_correctly_rejected: bool = False
        hint_used: bool = False
        hint_correctness_estimate: float = 0.5
        hint_actual_correctness: float = 0.5
        dominance_violations: int = 0
        rank_stability_maintained: bool = True
        ece_calibration_error: float = 0.05
    
    # Create mock trial results
    mock_trials = [
        MockTrialResult(MockHintQuality.GOLDEN, 45.0, False, True, 0.8, 1.0),  # Good golden
        MockTrialResult(MockHintQuality.GOLDEN, 35.0, False, True, 0.75, 1.0), # Marginal golden
        MockTrialResult(MockHintQuality.DECOY, -20.0, True, True, 0.2, 0.0),   # Rejected decoy
        MockTrialResult(MockHintQuality.DECOY, -15.0, True, True, 0.3, 0.0),   # Rejected decoy
    ]
    
    all_passed, summary, report = validate_v11_metrics(mock_trials)
    print(f"All gates passed: {all_passed}")
    print("\nDetailed Report:")
    print(report)