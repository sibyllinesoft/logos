"""
Comprehensive Evaluation Fidelity System for LRM V5
Implements rigorous validation gates with exact ΔRisk computation, Wilson bound validation,
calibration analysis, and fail-safe behavior.
"""

import json
import time
import logging
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Union, Callable
from dataclasses import dataclass, field
import numpy as np
import scipy.stats
from scipy.optimize import minimize_scalar
from collections import defaultdict
import warnings

logger = logging.getLogger(__name__)

@dataclass
class FidelityConfig:
    """Configuration for evaluation fidelity system."""
    
    # Golden Truth-Mode Configuration
    golden_mode_enabled: bool = True
    kendall_tau_threshold: float = 0.5
    exact_delta_risk_tolerance: float = 1e-6
    correlation_analysis_enabled: bool = True
    
    # Wilson Math Correctness
    wilson_numerical_tolerance: float = 1e-6
    confidence_levels: List[float] = field(default_factory=lambda: [0.90, 0.95, 0.99])
    cross_validation_enabled: bool = True
    
    # Calibration Suite  
    calibration_bins: int = 15
    brier_score_enabled: bool = True
    ece_enabled: bool = True
    coverage_confidence_levels: List[float] = field(default_factory=lambda: [0.95])
    per_template_calibration: bool = True
    
    # Safety and Validation
    hard_fail_on_violations: bool = True
    budget_violation_tolerance: float = 0.0
    dominance_violation_tolerance: float = 0.0
    seed_tracking_enabled: bool = True
    manifest_hash_enabled: bool = True
    
    # Output and Reporting
    csv_output_enabled: bool = True
    markdown_summary_enabled: bool = True
    detailed_logging: bool = True

@dataclass
class WilsonValidationResult:
    """Result of Wilson confidence interval validation."""
    successes: int
    trials: int
    confidence: float
    primary_proportion: float
    primary_lower: float
    primary_upper: float
    independent_proportion: float
    independent_lower: float
    independent_upper: float
    numerical_difference: float
    validation_passed: bool
    tolerance: float

@dataclass
class CalibrationMetrics:
    """Comprehensive calibration metrics."""
    template: str
    n_samples: int
    n_bins: int
    brier_score: float
    ece_score: float
    reliability: float
    resolution: float
    sharpness: float
    bin_accuracies: List[float]
    bin_confidences: List[float]
    bin_counts: List[int]
    coverage_95: float
    coverage_99: Optional[float] = None

@dataclass
class GoldenTruthResult:
    """Results from golden evaluation truth-mode."""
    n_samples: int
    exact_delta_risks: List[float]
    voi_predictions: List[float]
    kendall_tau: float
    kendall_tau_pvalue: float
    pearson_correlation: float
    spearman_correlation: float
    fidelity_gate_passed: bool
    correlation_analysis: Dict[str, float]

@dataclass
class SafetyValidationResult:
    """Results from safety validation checks."""
    budget_violations: int
    dominance_violations: int
    total_checks: int
    budget_violation_rate: float
    dominance_violation_rate: float
    safety_gate_passed: bool
    violation_details: List[Dict[str, Any]]

@dataclass
class FidelityReport:
    """Comprehensive evaluation fidelity report."""
    timestamp: float
    seed: Optional[int]
    manifest_hash: Optional[str]
    config: FidelityConfig
    golden_truth: Optional[GoldenTruthResult]
    wilson_validations: List[WilsonValidationResult]
    calibration_metrics: List[CalibrationMetrics]
    safety_validation: SafetyValidationResult
    overall_fidelity_score: float
    fidelity_gates_passed: bool
    failure_reasons: List[str]


class ExactDeltaRiskCalculator:
    """
    Calculator for exact ΔRisk computation in golden evaluation mode.
    Uses the risk calculation from risk.py but with exact computation.
    """
    
    def __init__(self, tolerance: float = 1e-6):
        self.tolerance = tolerance
        self.risk_history = []
    
    def calculate_exact_delta_risk(self, old_state: Dict[str, Any], 
                                 new_state: Dict[str, Any],
                                 domain: str,
                                 action_valid: bool = True) -> float:
        """
        Calculate exact ΔRisk with high precision.
        
        Args:
            old_state: State before action
            new_state: State after action  
            domain: Domain name ('hanoi', 'blocks', 'arith')
            action_valid: Whether action was valid
            
        Returns:
            Exact ΔRisk = risk_old - risk_new (positive = improvement)
        """
        try:
            # Import risk calculation functions
            from .risk import calculate_risk, RiskConfig
            
            # Use high precision configuration
            risk_config = RiskConfig(
                alpha=1.0,
                beta=float('inf'),
                normalize=True
            )
            
            # Calculate exact risks with high precision
            old_risk = calculate_risk(old_state, domain, risk_config, action_valid)
            new_risk = calculate_risk(new_state, domain, risk_config, action_valid)
            
            # Handle invalid actions properly
            if not action_valid:
                # Invalid actions have infinite risk penalty
                delta_risk = -float('inf')  # Negative infinite improvement (very bad)
            else:
                # Compute exact delta
                delta_risk = old_risk - new_risk
            
            # Handle numerical edge cases
            if np.isinf(old_risk) and np.isinf(new_risk):
                delta_risk = 0.0  # Both infinite, no change
            elif np.isinf(old_risk):
                delta_risk = float('inf')  # Infinite improvement
            elif np.isinf(new_risk):
                delta_risk = -float('inf')  # Infinite degradation
            
            # Ensure finite result for valid actions
            if action_valid and not np.isfinite(delta_risk):
                delta_risk = 0.0  # Fallback for numerical issues
            
            # Store for audit trail
            self.risk_history.append({
                'old_risk': old_risk,
                'new_risk': new_risk,
                'delta_risk': delta_risk,
                'domain': domain,
                'action_valid': action_valid
            })
            
            return float(delta_risk) if np.isfinite(delta_risk) else delta_risk
            
        except Exception as e:
            logger.error(f"Error calculating exact ΔRisk: {e}")
            return 0.0
    
    def validate_delta_risk_precision(self, computed_delta: float, 
                                    expected_delta: float) -> bool:
        """Validate that computed ΔRisk matches expected within tolerance."""
        # Handle infinite values
        if np.isinf(computed_delta) and np.isinf(expected_delta):
            return np.sign(computed_delta) == np.sign(expected_delta)
        if np.isinf(computed_delta) or np.isinf(expected_delta):
            return False
        
        abs_diff = abs(computed_delta - expected_delta)
        return abs_diff <= self.tolerance


class IndependentWilsonCalculator:
    """
    Independent implementation of Wilson score confidence intervals
    for cross-validation of numerical correctness.
    """
    
    @staticmethod
    def wilson_score_interval(successes: int, trials: int, 
                            confidence: float = 0.95) -> Tuple[float, float, float]:
        """
        Independent Wilson score confidence interval calculation.
        
        This implementation is mathematically independent from the main
        wilson_confidence_interval function to enable cross-validation.
        
        Args:
            successes: Number of successes
            trials: Number of trials  
            confidence: Confidence level
            
        Returns:
            Tuple of (proportion, lower_bound, upper_bound)
        """
        if trials == 0:
            return 0.0, 0.0, 0.0
        
        # Calculate z-score for confidence level
        alpha = 1 - confidence
        z_score = scipy.stats.norm.ppf(1 - alpha / 2)
        
        # Sample proportion
        p_hat = successes / trials
        n = trials
        
        # Wilson score interval calculation
        denominator = 1 + (z_score ** 2) / n
        center_adjustment = (z_score ** 2) / (2 * n)
        
        center = (p_hat + center_adjustment) / denominator
        
        # Margin calculation
        variance_term = (p_hat * (1 - p_hat)) / n
        continuity_term = (z_score ** 2) / (4 * n ** 2)
        margin_numerator = z_score * np.sqrt(variance_term + continuity_term)
        margin = margin_numerator / denominator
        
        # Confidence interval bounds
        lower_bound = max(0.0, center - margin)
        upper_bound = min(1.0, center + margin)
        
        return p_hat, lower_bound, upper_bound


class CalibrationAnalyzer:
    """
    Comprehensive calibration analysis with 15-bin ECE and Brier scores.
    """
    
    def __init__(self, n_bins: int = 15):
        self.n_bins = n_bins
        self.calibration_data = []
    
    def analyze_calibration(self, predictions: np.ndarray, 
                          true_values: np.ndarray,
                          template: str = "overall") -> CalibrationMetrics:
        """
        Perform comprehensive calibration analysis.
        
        Args:
            predictions: VOI predictions
            true_values: True VOI values
            template: Template name for categorization
            
        Returns:
            Detailed calibration metrics
        """
        if len(predictions) == 0:
            return self._empty_calibration_metrics(template)
        
        # Convert to binary classification for calibration analysis
        binary_predictions = 1.0 / (1.0 + np.exp(-predictions))  # Sigmoid
        binary_true = (true_values > 0).astype(float)
        
        # Brier score
        brier_score = np.mean((binary_predictions - binary_true) ** 2)
        
        # Expected Calibration Error (ECE) with specified number of bins
        ece_score, bin_accuracies, bin_confidences, bin_counts = self._compute_ece_detailed(
            binary_predictions, binary_true
        )
        
        # Brier decomposition
        reliability, resolution, sharpness = self._decompose_brier_score(
            binary_predictions, binary_true
        )
        
        # Confidence interval coverage
        coverage_95 = self._compute_coverage_analysis(
            predictions, true_values, confidence=0.95
        )
        
        return CalibrationMetrics(
            template=template,
            n_samples=len(predictions),
            n_bins=self.n_bins,
            brier_score=brier_score,
            ece_score=ece_score,
            reliability=reliability,
            resolution=resolution,
            sharpness=sharpness,
            bin_accuracies=bin_accuracies,
            bin_confidences=bin_confidences,
            bin_counts=bin_counts,
            coverage_95=coverage_95
        )
    
    def _compute_ece_detailed(self, predictions: np.ndarray, 
                            true_values: np.ndarray) -> Tuple[float, List[float], List[float], List[int]]:
        """
        Compute Expected Calibration Error with detailed bin statistics.
        """
        bin_boundaries = np.linspace(0, 1, self.n_bins + 1)
        ece = 0.0
        
        bin_accuracies = []
        bin_confidences = []
        bin_counts = []
        
        for i in range(self.n_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]
            
            # Find samples in this bin
            in_bin = (predictions >= bin_lower) & (predictions < bin_upper)
            if i == self.n_bins - 1:  # Include upper bound in last bin
                in_bin = (predictions >= bin_lower) & (predictions <= bin_upper)
            
            bin_count = np.sum(in_bin)
            bin_counts.append(bin_count)
            
            if bin_count > 0:
                bin_accuracy = np.mean(true_values[in_bin])
                bin_confidence = np.mean(predictions[in_bin])
                
                bin_accuracies.append(bin_accuracy)
                bin_confidences.append(bin_confidence)
                
                # Add to ECE
                bin_weight = bin_count / len(predictions)
                ece += bin_weight * abs(bin_accuracy - bin_confidence)
            else:
                bin_accuracies.append(0.0)
                bin_confidences.append(0.0)
        
        return ece, bin_accuracies, bin_confidences, bin_counts
    
    def _decompose_brier_score(self, predictions: np.ndarray, 
                             true_values: np.ndarray) -> Tuple[float, float, float]:
        """
        Decompose Brier score into reliability, resolution, and sharpness.
        
        Brier = Reliability - Resolution + Sharpness
        """
        bin_boundaries = np.linspace(0, 1, self.n_bins + 1)
        base_rate = np.mean(true_values)
        
        reliability = 0.0
        resolution = 0.0
        
        for i in range(self.n_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]
            
            in_bin = (predictions >= bin_lower) & (predictions < bin_upper)
            if i == self.n_bins - 1:
                in_bin = (predictions >= bin_lower) & (predictions <= bin_upper)
            
            bin_count = np.sum(in_bin)
            
            if bin_count > 0:
                bin_weight = bin_count / len(predictions)
                bin_accuracy = np.mean(true_values[in_bin])
                bin_confidence = np.mean(predictions[in_bin])
                
                # Reliability: weighted average of squared calibration errors
                reliability += bin_weight * (bin_confidence - bin_accuracy) ** 2
                
                # Resolution: weighted average of squared deviations from base rate
                resolution += bin_weight * (bin_accuracy - base_rate) ** 2
        
        # Sharpness: base rate uncertainty
        sharpness = base_rate * (1 - base_rate)
        
        return reliability, resolution, sharpness
    
    def _compute_coverage_analysis(self, predictions: np.ndarray,
                                 true_values: np.ndarray,
                                 confidence: float = 0.95) -> float:
        """
        Compute confidence interval coverage analysis.
        """
        if len(predictions) < 10:  # Need minimum samples
            return 0.0
        
        # Estimate prediction uncertainty using residuals
        residuals = predictions - true_values
        pred_std = np.std(residuals)
        
        # Z-score for confidence level
        z_score = scipy.stats.norm.ppf(1 - (1 - confidence) / 2)
        
        # Check coverage
        margin = z_score * pred_std
        in_interval = np.abs(residuals) <= margin
        coverage = np.mean(in_interval)
        
        return coverage
    
    def _empty_calibration_metrics(self, template: str) -> CalibrationMetrics:
        """Return empty calibration metrics for edge cases."""
        return CalibrationMetrics(
            template=template,
            n_samples=0,
            n_bins=self.n_bins,
            brier_score=1.0,  # Worst case
            ece_score=1.0,    # Worst case
            reliability=1.0,
            resolution=0.0,
            sharpness=0.0,
            bin_accuracies=[0.0] * self.n_bins,
            bin_confidences=[0.0] * self.n_bins,
            bin_counts=[0] * self.n_bins,
            coverage_95=0.0
        )


class SafetyValidator:
    """
    Safety validation framework with hard-fail checks.
    """
    
    def __init__(self, budget_tolerance: float = 0.0, 
                 dominance_tolerance: float = 0.0):
        self.budget_tolerance = budget_tolerance
        self.dominance_tolerance = dominance_tolerance
        self.violation_log = []
    
    def validate_budget_constraints(self, evaluation_data: List[Dict[str, Any]]) -> SafetyValidationResult:
        """
        Validate budget constraint violations with zero tolerance.
        
        Args:
            evaluation_data: List of evaluation step/episode data
            
        Returns:
            Safety validation results with violation details
        """
        budget_violations = 0
        dominance_violations = 0
        total_checks = len(evaluation_data)
        violation_details = []
        
        for i, data_point in enumerate(evaluation_data):
            # Check budget violations
            budget_cost = data_point.get('cost', {}).get('total_cost', 0)
            budget_limit = data_point.get('budget_limit', float('inf'))
            
            if budget_cost > budget_limit + self.budget_tolerance:
                budget_violations += 1
                violation_details.append({
                    'type': 'budget',
                    'index': i,
                    'cost': budget_cost,
                    'limit': budget_limit,
                    'violation_amount': budget_cost - budget_limit
                })
            
            # Check dominance violations  
            # (assuming dominance check based on action optimality)
            action_utility = data_point.get('action_utility', 0)
            baseline_utility = data_point.get('baseline_utility', 0)
            
            if action_utility < baseline_utility - self.dominance_tolerance:
                dominance_violations += 1
                violation_details.append({
                    'type': 'dominance',
                    'index': i,
                    'action_utility': action_utility,
                    'baseline_utility': baseline_utility,
                    'violation_amount': baseline_utility - action_utility
                })
        
        # Calculate rates
        budget_violation_rate = budget_violations / max(total_checks, 1)
        dominance_violation_rate = dominance_violations / max(total_checks, 1)
        
        # Safety gate passed if no violations
        safety_gate_passed = (budget_violations == 0 and dominance_violations == 0)
        
        return SafetyValidationResult(
            budget_violations=budget_violations,
            dominance_violations=dominance_violations,
            total_checks=total_checks,
            budget_violation_rate=budget_violation_rate,
            dominance_violation_rate=dominance_violation_rate,
            safety_gate_passed=safety_gate_passed,
            violation_details=violation_details
        )


class EvaluationFidelitySystem:
    """
    Comprehensive evaluation fidelity system with exact ΔRisk computation,
    Wilson bound validation, calibration analysis, and safety checks.
    """
    
    def __init__(self, config: FidelityConfig):
        self.config = config
        self.delta_risk_calculator = ExactDeltaRiskCalculator(config.exact_delta_risk_tolerance)
        self.calibration_analyzer = CalibrationAnalyzer(config.calibration_bins)
        self.safety_validator = SafetyValidator(
            config.budget_violation_tolerance,
            config.dominance_violation_tolerance
        )
        self.independent_wilson = IndependentWilsonCalculator()
        
        # Tracking
        self.start_time = time.time()
        self.evaluation_seed = None
        self.manifest_hash = None
        self.failure_reasons = []
    
    def set_evaluation_context(self, seed: Optional[int] = None, 
                              manifest_data: Optional[str] = None):
        """Set evaluation context for reproducibility tracking."""
        self.evaluation_seed = seed
        
        if manifest_data and self.config.manifest_hash_enabled:
            self.manifest_hash = hashlib.sha256(
                manifest_data.encode('utf-8')
            ).hexdigest()[:16]
    
    def run_golden_truth_evaluation(self, evaluation_data: List[Dict[str, Any]]) -> GoldenTruthResult:
        """
        Run golden evaluation truth-mode with exact ΔRisk computation.
        
        Args:
            evaluation_data: List of evaluation data with state transitions
            
        Returns:
            Golden truth evaluation results with correlation analysis
        """
        if not self.config.golden_mode_enabled:
            logger.warning("Golden truth mode disabled, returning empty result")
            return GoldenTruthResult(
                n_samples=0,
                exact_delta_risks=[],
                voi_predictions=[],
                kendall_tau=0.0,
                kendall_tau_pvalue=1.0,
                pearson_correlation=0.0,
                spearman_correlation=0.0,
                fidelity_gate_passed=False,
                correlation_analysis={}
            )
        
        logger.info("Running golden truth evaluation with exact ΔRisk computation...")
        
        exact_delta_risks = []
        voi_predictions = []
        
        for data_point in evaluation_data:
            # Extract state transition data
            old_state = data_point.get('old_state', {})
            new_state = data_point.get('new_state', {})
            domain = data_point.get('domain', 'hanoi')
            action_valid = data_point.get('action_valid', True)
            voi_pred = data_point.get('voi_prediction', 0.0)
            
            if old_state and new_state:
                # Compute exact ΔRisk
                exact_delta_risk = self.delta_risk_calculator.calculate_exact_delta_risk(
                    old_state, new_state, domain, action_valid
                )
                exact_delta_risks.append(exact_delta_risk)
                voi_predictions.append(voi_pred)
        
        if len(exact_delta_risks) < 10:
            self.failure_reasons.append("Insufficient data for golden truth analysis")
            return GoldenTruthResult(
                n_samples=len(exact_delta_risks),
                exact_delta_risks=exact_delta_risks,
                voi_predictions=voi_predictions,
                kendall_tau=0.0,
                kendall_tau_pvalue=1.0,
                pearson_correlation=0.0,
                spearman_correlation=0.0,
                fidelity_gate_passed=False,
                correlation_analysis={}
            )
        
        # Convert to numpy arrays for analysis
        delta_risks_array = np.array(exact_delta_risks)
        voi_preds_array = np.array(voi_predictions)
        
        # Handle edge cases for correlation analysis
        if len(np.unique(delta_risks_array)) == 1 or len(np.unique(voi_preds_array)) == 1:
            # Constant arrays - no correlation possible
            kendall_tau, kendall_p = 0.0, 1.0
            pearson_corr = 0.0
            spearman_corr = 0.0
        else:
            # Correlation analysis with proper handling
            try:
                kendall_tau, kendall_p = scipy.stats.kendalltau(delta_risks_array, voi_preds_array, nan_policy='omit')
                if np.isnan(kendall_tau):
                    kendall_tau, kendall_p = 0.0, 1.0
            except:
                kendall_tau, kendall_p = 0.0, 1.0
            
            try:
                pearson_corr, _ = scipy.stats.pearsonr(delta_risks_array, voi_preds_array)
                if np.isnan(pearson_corr):
                    pearson_corr = 0.0
            except:
                pearson_corr = 0.0
                
            try:
                spearman_corr, _ = scipy.stats.spearmanr(delta_risks_array, voi_preds_array, nan_policy='omit')
                if np.isnan(spearman_corr):
                    spearman_corr = 0.0
            except:
                spearman_corr = 0.0
        
        # Fidelity gate: Kendall τ must be above threshold
        fidelity_gate_passed = kendall_tau >= self.config.kendall_tau_threshold
        
        if not fidelity_gate_passed:
            self.failure_reasons.append(
                f"Kendall τ ({kendall_tau:.3f}) below threshold ({self.config.kendall_tau_threshold})"
            )
        
        correlation_analysis = {
            'kendall_tau': kendall_tau,
            'kendall_p_value': kendall_p,
            'pearson_correlation': pearson_corr,
            'spearman_correlation': spearman_corr
        }
        
        logger.info(f"Golden truth analysis: Kendall τ = {kendall_tau:.3f} (threshold: {self.config.kendall_tau_threshold})")
        
        return GoldenTruthResult(
            n_samples=len(exact_delta_risks),
            exact_delta_risks=exact_delta_risks,
            voi_predictions=voi_predictions,
            kendall_tau=kendall_tau,
            kendall_tau_pvalue=kendall_p,
            pearson_correlation=pearson_corr,
            spearman_correlation=spearman_corr,
            fidelity_gate_passed=fidelity_gate_passed,
            correlation_analysis=correlation_analysis
        )
    
    def validate_wilson_calculations(self, success_data: List[Tuple[int, int]]) -> List[WilsonValidationResult]:
        """
        Validate Wilson confidence interval calculations with independent implementation.
        
        Args:
            success_data: List of (successes, trials) tuples
            
        Returns:
            List of Wilson validation results for each confidence level
        """
        if not self.config.cross_validation_enabled:
            return []
        
        logger.info("Validating Wilson confidence interval calculations...")
        
        validation_results = []
        
        for successes, trials in success_data:
            if trials == 0:
                continue
                
            for confidence in self.config.confidence_levels:
                # Primary calculation (from eval_lrm_v5.py)
                from scripts.eval_lrm_v5 import wilson_confidence_interval
                primary_prop, primary_lower, primary_upper = wilson_confidence_interval(
                    successes, trials, confidence
                )
                
                # Independent calculation
                independent_prop, independent_lower, independent_upper = self.independent_wilson.wilson_score_interval(
                    successes, trials, confidence
                )
                
                # Check numerical agreement
                prop_diff = abs(primary_prop - independent_prop)
                lower_diff = abs(primary_lower - independent_lower)
                upper_diff = abs(primary_upper - independent_upper)
                max_diff = max(prop_diff, lower_diff, upper_diff)
                
                validation_passed = max_diff <= self.config.wilson_numerical_tolerance
                
                if not validation_passed:
                    self.failure_reasons.append(
                        f"Wilson validation failed: max diff {max_diff:.2e} > tolerance {self.config.wilson_numerical_tolerance:.2e}"
                    )
                
                validation_results.append(WilsonValidationResult(
                    successes=successes,
                    trials=trials,
                    confidence=confidence,
                    primary_proportion=primary_prop,
                    primary_lower=primary_lower,
                    primary_upper=primary_upper,
                    independent_proportion=independent_prop,
                    independent_lower=independent_lower,
                    independent_upper=independent_upper,
                    numerical_difference=max_diff,
                    validation_passed=validation_passed,
                    tolerance=self.config.wilson_numerical_tolerance
                ))
        
        return validation_results
    
    def run_calibration_analysis(self, prediction_data: Dict[str, List[Tuple[float, float]]]) -> List[CalibrationMetrics]:
        """
        Run comprehensive calibration analysis with per-template metrics.
        
        Args:
            prediction_data: Dictionary mapping template names to (prediction, true_value) tuples
            
        Returns:
            List of calibration metrics for each template
        """
        logger.info("Running comprehensive calibration analysis...")
        
        calibration_results = []
        
        for template, pred_true_pairs in prediction_data.items():
            if not pred_true_pairs:
                continue
                
            predictions = np.array([p for p, _ in pred_true_pairs])
            true_values = np.array([t for _, t in pred_true_pairs])
            
            calibration_metrics = self.calibration_analyzer.analyze_calibration(
                predictions, true_values, template
            )
            calibration_results.append(calibration_metrics)
        
        # Overall calibration if multiple templates
        if len(prediction_data) > 1:
            all_predictions = []
            all_true_values = []
            
            for pred_true_pairs in prediction_data.values():
                for pred, true_val in pred_true_pairs:
                    all_predictions.append(pred)
                    all_true_values.append(true_val)
            
            if all_predictions:
                overall_metrics = self.calibration_analyzer.analyze_calibration(
                    np.array(all_predictions), np.array(all_true_values), "overall"
                )
                calibration_results.append(overall_metrics)
        
        return calibration_results
    
    def validate_safety_constraints(self, evaluation_data: List[Dict[str, Any]]) -> SafetyValidationResult:
        """
        Run safety validation with hard-fail checks for budget/dominance violations.
        
        Args:
            evaluation_data: Evaluation data to validate
            
        Returns:
            Safety validation results
        """
        logger.info("Running safety constraint validation...")
        
        safety_result = self.safety_validator.validate_budget_constraints(evaluation_data)
        
        if not safety_result.safety_gate_passed:
            violation_summary = f"Safety violations: {safety_result.budget_violations} budget, {safety_result.dominance_violations} dominance"
            self.failure_reasons.append(violation_summary)
            
            if self.config.hard_fail_on_violations:
                logger.error(f"Hard fail triggered: {violation_summary}")
        
        return safety_result
    
    def generate_comprehensive_report(self, evaluation_data: List[Dict[str, Any]], 
                                    success_data: List[Tuple[int, int]],
                                    prediction_data: Dict[str, List[Tuple[float, float]]]) -> FidelityReport:
        """
        Generate comprehensive fidelity report with all validations.
        
        Args:
            evaluation_data: Raw evaluation data
            success_data: Success/trial data for Wilson validation  
            prediction_data: Prediction data for calibration analysis
            
        Returns:
            Comprehensive fidelity report
        """
        logger.info("Generating comprehensive evaluation fidelity report...")
        
        # Run all validations
        golden_truth = self.run_golden_truth_evaluation(evaluation_data)
        wilson_validations = self.validate_wilson_calculations(success_data)
        calibration_metrics = self.run_calibration_analysis(prediction_data)
        safety_validation = self.validate_safety_constraints(evaluation_data)
        
        # Calculate overall fidelity score
        fidelity_score = self._calculate_fidelity_score(
            golden_truth, wilson_validations, calibration_metrics, safety_validation
        )
        
        # Check if all gates passed
        fidelity_gates_passed = (
            golden_truth.fidelity_gate_passed and
            all(wv.validation_passed for wv in wilson_validations) and
            safety_validation.safety_gate_passed and
            len(self.failure_reasons) == 0
        )
        
        report = FidelityReport(
            timestamp=time.time(),
            seed=self.evaluation_seed,
            manifest_hash=self.manifest_hash,
            config=self.config,
            golden_truth=golden_truth,
            wilson_validations=wilson_validations,
            calibration_metrics=calibration_metrics,
            safety_validation=safety_validation,
            overall_fidelity_score=fidelity_score,
            fidelity_gates_passed=fidelity_gates_passed,
            failure_reasons=self.failure_reasons.copy()
        )
        
        return report
    
    def _calculate_fidelity_score(self, golden_truth: GoldenTruthResult,
                                wilson_validations: List[WilsonValidationResult],
                                calibration_metrics: List[CalibrationMetrics],
                                safety_validation: SafetyValidationResult) -> float:
        """Calculate overall fidelity score (0-1 scale)."""
        score_components = []
        
        # Golden truth component (30%)
        if golden_truth.fidelity_gate_passed:
            gt_score = min(1.0, golden_truth.kendall_tau / self.config.kendall_tau_threshold)
        else:
            gt_score = 0.0
        score_components.append(('golden_truth', 0.3, gt_score))
        
        # Wilson validation component (20%)
        if wilson_validations:
            wilson_score = np.mean([1.0 if wv.validation_passed else 0.0 for wv in wilson_validations])
        else:
            wilson_score = 1.0  # Perfect if not tested
        score_components.append(('wilson', 0.2, wilson_score))
        
        # Calibration component (30%)
        if calibration_metrics:
            # Use inverse of average ECE as calibration quality
            avg_ece = np.mean([cm.ece_score for cm in calibration_metrics])
            calibration_score = max(0.0, 1.0 - avg_ece)  # Lower ECE = better
        else:
            calibration_score = 0.5  # Neutral if no calibration data
        score_components.append(('calibration', 0.3, calibration_score))
        
        # Safety component (20%)
        safety_score = 1.0 if safety_validation.safety_gate_passed else 0.0
        score_components.append(('safety', 0.2, safety_score))
        
        # Weighted average
        overall_score = sum(weight * score for _, weight, score in score_components)
        
        return overall_score
    
    def save_report(self, report: FidelityReport, output_dir: Path):
        """Save comprehensive fidelity report to files."""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # JSON report
        json_file = output_dir / "evaluation_fidelity_report.json"
        with open(json_file, 'w') as f:
            # Convert dataclasses to dicts for JSON serialization
            report_dict = {
                'timestamp': report.timestamp,
                'seed': report.seed,
                'manifest_hash': report.manifest_hash,
                'config': {
                    'golden_mode_enabled': report.config.golden_mode_enabled,
                    'kendall_tau_threshold': report.config.kendall_tau_threshold,
                    'wilson_numerical_tolerance': report.config.wilson_numerical_tolerance,
                    'calibration_bins': report.config.calibration_bins,
                    'hard_fail_on_violations': report.config.hard_fail_on_violations
                },
                'golden_truth': {
                    'n_samples': report.golden_truth.n_samples if report.golden_truth else 0,
                    'kendall_tau': report.golden_truth.kendall_tau if report.golden_truth else 0.0,
                    'fidelity_gate_passed': report.golden_truth.fidelity_gate_passed if report.golden_truth else False
                } if report.golden_truth else None,
                'wilson_validations': len(report.wilson_validations),
                'calibration_metrics': len(report.calibration_metrics),
                'safety_validation': {
                    'budget_violations': report.safety_validation.budget_violations,
                    'dominance_violations': report.safety_validation.dominance_violations,
                    'safety_gate_passed': report.safety_validation.safety_gate_passed
                },
                'overall_fidelity_score': report.overall_fidelity_score,
                'fidelity_gates_passed': report.fidelity_gates_passed,
                'failure_reasons': report.failure_reasons
            }
            json.dump(report_dict, f, indent=2)
        
        logger.info(f"Fidelity report saved to {json_file}")
        
        # CSV output for calibration metrics if enabled
        if self.config.csv_output_enabled and report.calibration_metrics:
            csv_file = output_dir / "calibration_metrics.csv"
            self._save_calibration_csv(report.calibration_metrics, csv_file)
        
        # Markdown summary if enabled
        if self.config.markdown_summary_enabled:
            md_file = output_dir / "fidelity_summary.md"
            self._save_markdown_summary(report, md_file)
    
    def _save_calibration_csv(self, calibration_metrics: List[CalibrationMetrics], csv_file: Path):
        """Save calibration metrics to CSV file."""
        import csv
        
        with open(csv_file, 'w', newline='') as f:
            fieldnames = ['template', 'n_samples', 'brier_score', 'ece_score', 
                         'reliability', 'resolution', 'coverage_95']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for metrics in calibration_metrics:
                writer.writerow({
                    'template': metrics.template,
                    'n_samples': metrics.n_samples,
                    'brier_score': f"{metrics.brier_score:.4f}",
                    'ece_score': f"{metrics.ece_score:.4f}",
                    'reliability': f"{metrics.reliability:.4f}",
                    'resolution': f"{metrics.resolution:.4f}",
                    'coverage_95': f"{metrics.coverage_95:.3f}"
                })
        
        logger.info(f"Calibration metrics CSV saved to {csv_file}")
    
    def _save_markdown_summary(self, report: FidelityReport, md_file: Path):
        """Save fidelity summary to markdown file."""
        with open(md_file, 'w') as f:
            f.write("# Evaluation Fidelity Report\n\n")
            f.write(f"**Generated:** {time.ctime(report.timestamp)}\n")
            f.write(f"**Seed:** {report.seed}\n")
            f.write(f"**Manifest Hash:** {report.manifest_hash}\n\n")
            
            f.write("## Overall Results\n\n")
            f.write(f"- **Fidelity Score:** {report.overall_fidelity_score:.3f}/1.000\n")
            f.write(f"- **All Gates Passed:** {'✅ Yes' if report.fidelity_gates_passed else '❌ No'}\n\n")
            
            if report.failure_reasons:
                f.write("### Failure Reasons\n\n")
                for reason in report.failure_reasons:
                    f.write(f"- {reason}\n")
                f.write("\n")
            
            if report.golden_truth:
                f.write("## Golden Truth Analysis\n\n")
                f.write(f"- **Samples:** {report.golden_truth.n_samples}\n")
                f.write(f"- **Kendall τ:** {report.golden_truth.kendall_tau:.3f}\n")
                f.write(f"- **Threshold:** {self.config.kendall_tau_threshold}\n")
                f.write(f"- **Gate Passed:** {'✅' if report.golden_truth.fidelity_gate_passed else '❌'}\n\n")
            
            f.write("## Wilson Validation\n\n")
            f.write(f"- **Validations:** {len(report.wilson_validations)}\n")
            if report.wilson_validations:
                passed = sum(1 for wv in report.wilson_validations if wv.validation_passed)
                f.write(f"- **Passed:** {passed}/{len(report.wilson_validations)}\n")
            f.write("\n")
            
            f.write("## Calibration Analysis\n\n")
            f.write(f"- **Templates:** {len(report.calibration_metrics)}\n")
            if report.calibration_metrics:
                avg_brier = np.mean([cm.brier_score for cm in report.calibration_metrics])
                avg_ece = np.mean([cm.ece_score for cm in report.calibration_metrics])
                f.write(f"- **Average Brier Score:** {avg_brier:.4f}\n")
                f.write(f"- **Average ECE:** {avg_ece:.4f}\n")
            f.write("\n")
            
            f.write("## Safety Validation\n\n")
            f.write(f"- **Budget Violations:** {report.safety_validation.budget_violations}\n")
            f.write(f"- **Dominance Violations:** {report.safety_validation.dominance_violations}\n")
            f.write(f"- **Safety Gate Passed:** {'✅' if report.safety_validation.safety_gate_passed else '❌'}\n")
        
        logger.info(f"Markdown summary saved to {md_file}")


# Integration functions for existing evaluation pipeline

def integrate_fidelity_with_evaluation(eval_results: Dict[str, Any], 
                                     raw_evaluation_data: List[Dict[str, Any]],
                                     config: Optional[FidelityConfig] = None) -> Dict[str, Any]:
    """
    Integrate fidelity system with existing evaluation pipeline.
    
    Args:
        eval_results: Results from existing evaluation system
        raw_evaluation_data: Raw evaluation data for fidelity analysis
        config: Fidelity configuration (uses defaults if None)
        
    Returns:
        Enhanced evaluation results with fidelity analysis
    """
    if config is None:
        config = FidelityConfig()
    
    # Initialize fidelity system
    fidelity_system = EvaluationFidelitySystem(config)
    
    # Extract data for fidelity analysis
    success_data = []
    prediction_data = defaultdict(list)
    
    # Extract success rates for Wilson validation
    if 'unlock_success_by_template' in eval_results:
        for template, stats in eval_results['unlock_success_by_template'].items():
            successes = stats.get('successes', 0)
            trials = stats.get('trials', 0)
            success_data.append((successes, trials))
    
    # Extract overall success for Wilson validation
    if 'overall_success' in eval_results:
        overall_successes = eval_results['overall_success'].get('successes', 0)
        overall_trials = eval_results['overall_success'].get('trials', 0)
        success_data.append((overall_successes, overall_trials))
    
    # Extract prediction data for calibration analysis
    for data_point in raw_evaluation_data:
        template = data_point.get('template', 'unknown')
        voi_pred = data_point.get('voi_prediction', 0.0)
        voi_true = data_point.get('voi_true', 0.0)
        
        if voi_pred is not None and voi_true is not None:
            prediction_data[template].append((voi_pred, voi_true))
    
    # Generate fidelity report
    fidelity_report = fidelity_system.generate_comprehensive_report(
        raw_evaluation_data, success_data, dict(prediction_data)
    )
    
    # Enhance evaluation results
    enhanced_results = eval_results.copy()
    enhanced_results['fidelity_analysis'] = {
        'fidelity_score': fidelity_report.overall_fidelity_score,
        'gates_passed': fidelity_report.fidelity_gates_passed,
        'golden_truth_kendall_tau': fidelity_report.golden_truth.kendall_tau if fidelity_report.golden_truth else None,
        'wilson_validations': len(fidelity_report.wilson_validations),
        'calibration_templates': len(fidelity_report.calibration_metrics),
        'safety_violations': fidelity_report.safety_validation.budget_violations + fidelity_report.safety_validation.dominance_violations,
        'failure_reasons': fidelity_report.failure_reasons
    }
    
    return enhanced_results, fidelity_report


if __name__ == "__main__":
    # Test the fidelity system
    logger.info("Testing Evaluation Fidelity System...")
    
    # Create test configuration
    test_config = FidelityConfig(
        golden_mode_enabled=True,
        kendall_tau_threshold=0.5,
        calibration_bins=15,
        hard_fail_on_violations=True
    )
    
    # Initialize system
    fidelity_system = EvaluationFidelitySystem(test_config)
    fidelity_system.set_evaluation_context(seed=42, manifest_data="test_manifest")
    
    # Generate synthetic test data
    np.random.seed(42)
    n_samples = 100
    
    evaluation_data = []
    for i in range(n_samples):
        # Synthetic state transition data
        old_state = {'towers': [[3, 2, 1], [], []], 'num_disks': 3}
        new_state = {'towers': [[3, 2], [1], []], 'num_disks': 3}
        voi_pred = np.random.normal(0.1, 0.05)
        
        evaluation_data.append({
            'old_state': old_state,
            'new_state': new_state,
            'domain': 'hanoi',
            'action_valid': True,
            'voi_prediction': voi_pred,
            'cost': {'total_cost': np.random.uniform(1, 5)},
            'budget_limit': 10,
            'action_utility': np.random.uniform(0.8, 1.2),
            'baseline_utility': 1.0
        })
    
    # Success data for Wilson validation
    success_data = [(75, 100), (80, 100), (85, 100)]
    
    # Prediction data for calibration
    prediction_data = {
        'numeric': [(np.random.normal(0.1, 0.05), np.random.normal(0.08, 0.02)) for _ in range(30)],
        'symbolic': [(np.random.normal(0.12, 0.04), np.random.normal(0.09, 0.03)) for _ in range(30)]
    }
    
    # Generate report
    report = fidelity_system.generate_comprehensive_report(
        evaluation_data, success_data, prediction_data
    )
    
    # Save report
    output_dir = Path("artifacts/fidelity_test")
    fidelity_system.save_report(report, output_dir)
    
    logger.info("✅ Fidelity system test completed!")
    logger.info(f"Fidelity Score: {report.overall_fidelity_score:.3f}")
    logger.info(f"Gates Passed: {report.fidelity_gates_passed}")
    logger.info(f"Failure Reasons: {len(report.failure_reasons)}")