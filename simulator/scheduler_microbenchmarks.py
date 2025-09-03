"""
Comprehensive Scheduler Microbenchmarks with Off-Policy Replay Validation
Isolates epistemic reasoning performance from environment noise through replay evaluation.
"""

import json
import logging
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Any, List, Tuple, Optional, Callable, Union
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import entropy, pearsonr, spearmanr
from sklearn.metrics import r2_score
import torch
from collections import defaultdict, deque
import warnings

from simulator.calibration import VOICalibrator, CalibrationResult
from simulator.risk import RiskConfig
from simulator.floor_context import FloorContextManager

logger = logging.getLogger(__name__)

@dataclass
class ReplayLogEntry:
    """Single logged decision for off-policy replay."""
    step_id: str
    timestamp: float
    belief_state: Dict[str, Any]
    action_slate: List[Dict[str, Any]]
    chosen_action: Dict[str, Any]
    predicted_delta_risk: float
    predicted_cost: float
    predicted_voi: float
    realized_delta_risk: float
    realized_cost: float
    environment_context: Dict[str, Any]
    probe_type: Optional[str] = None
    probe_entropy_before: Optional[float] = None
    probe_entropy_after: Optional[float] = None

@dataclass
class EntropyAnalysisResult:
    """Results from probe choice entropy analysis."""
    initial_entropy: float
    final_entropy: float
    entropy_trajectory: List[float]
    convergence_step: Optional[int]  # Step where entropy stabilized
    monotonicity_violations: int  # Number of entropy increases
    max_entropy_increase: float  # Largest single entropy increase
    entropy_rate: float  # Average entropy decrease per step
    converged: bool  # Whether entropy showed clear convergence
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'initial_entropy': self.initial_entropy,
            'final_entropy': self.final_entropy,
            'entropy_trajectory': self.entropy_trajectory,
            'convergence_step': self.convergence_step,
            'monotonicity_violations': self.monotonicity_violations,
            'max_entropy_increase': self.max_entropy_increase,
            'entropy_rate': self.entropy_rate,
            'converged': self.converged
        }

@dataclass
class OffPolicyReplayResult:
    """Results from off-policy replay evaluation."""
    correlation_delta_risk: float  # Correlation between predicted and realized ΔRisk
    correlation_cost: float  # Correlation between predicted and realized cost
    r2_delta_risk: float  # R² for ΔRisk prediction
    r2_cost: float  # R² for cost prediction
    slope_delta_risk: float  # Regression slope for ΔRisk
    slope_cost: float  # Regression slope for cost
    rmse_delta_risk: float  # Root mean square error for ΔRisk
    rmse_cost: float  # Root mean square error for cost
    n_samples: int  # Number of replay samples
    acceptance_criteria_met: bool  # Whether slope ∈ [0.9, 1.1] and R² ≥ 0.6
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'correlation_delta_risk': self.correlation_delta_risk,
            'correlation_cost': self.correlation_cost,
            'r2_delta_risk': self.r2_delta_risk,
            'r2_cost': self.r2_cost,
            'slope_delta_risk': self.slope_delta_risk,
            'slope_cost': self.slope_cost,
            'rmse_delta_risk': self.rmse_delta_risk,
            'rmse_cost': self.rmse_cost,
            'n_samples': self.n_samples,
            'acceptance_criteria_met': self.acceptance_criteria_met
        }

@dataclass
class SchedulerPerformanceMetrics:
    """Comprehensive scheduler performance metrics."""
    off_policy_replay: OffPolicyReplayResult
    entropy_analysis: EntropyAnalysisResult
    calibration_result: Optional[CalibrationResult]
    voi_prediction_accuracy: float
    probe_efficiency: float  # ΔRisk/cost ratio for probe actions
    convergence_time_ms: float  # Time to entropy convergence
    statistical_significance: Dict[str, float]  # p-values for various tests
    domain: str
    template: str
    noise_regime: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'off_policy_replay': self.off_policy_replay.to_dict(),
            'entropy_analysis': self.entropy_analysis.to_dict(),
            'calibration_result': self.calibration_result.__dict__ if self.calibration_result else None,
            'voi_prediction_accuracy': self.voi_prediction_accuracy,
            'probe_efficiency': self.probe_efficiency,
            'convergence_time_ms': self.convergence_time_ms,
            'statistical_significance': self.statistical_significance,
            'domain': self.domain,
            'template': self.template,
            'noise_regime': self.noise_regime
        }

class OffPolicyReplayEvaluator:
    """
    Off-policy replay evaluator for scheduler microbenchmarks.
    
    Runs scheduler on logged belief states with fixed action slates to isolate
    scheduler prediction quality from environment noise.
    """
    
    def __init__(self, risk_config: Optional[RiskConfig] = None):
        self.risk_config = risk_config or RiskConfig()
        self.replay_log: List[ReplayLogEntry] = []
        
    def log_decision(self, entry: ReplayLogEntry) -> None:
        """Log a decision for later replay evaluation."""
        self.replay_log.append(entry)
    
    def evaluate_replay_correlation(self, 
                                   log_entries: Optional[List[ReplayLogEntry]] = None) -> OffPolicyReplayResult:
        """
        Evaluate correlation between predicted and realized outcomes.
        
        Args:
            log_entries: Replay log entries. Uses self.replay_log if None.
            
        Returns:
            OffPolicyReplayResult with correlation metrics
        """
        entries = log_entries or self.replay_log
        
        if len(entries) < 10:
            logger.warning(f"Insufficient replay data: {len(entries)} entries")
            return self._create_empty_replay_result(len(entries))
        
        # Extract predictions and realizations
        predicted_delta_risk = np.array([e.predicted_delta_risk for e in entries])
        realized_delta_risk = np.array([e.realized_delta_risk for e in entries])
        predicted_cost = np.array([e.predicted_cost for e in entries])
        realized_cost = np.array([e.realized_cost for e in entries])
        
        # Remove invalid entries (inf, nan)
        valid_mask = (
            np.isfinite(predicted_delta_risk) & 
            np.isfinite(realized_delta_risk) & 
            np.isfinite(predicted_cost) & 
            np.isfinite(realized_cost)
        )
        
        if not np.any(valid_mask):
            logger.warning("No valid replay entries found")
            return self._create_empty_replay_result(len(entries))
        
        pred_dr = predicted_delta_risk[valid_mask]
        real_dr = realized_delta_risk[valid_mask]
        pred_cost = predicted_cost[valid_mask]
        real_cost = realized_cost[valid_mask]
        
        # Compute correlations
        try:
            corr_dr, _ = pearsonr(pred_dr, real_dr) if len(pred_dr) > 1 else (0.0, 1.0)
            corr_cost, _ = pearsonr(pred_cost, real_cost) if len(pred_cost) > 1 else (0.0, 1.0)
        except Exception as e:
            logger.warning(f"Correlation computation failed: {e}")
            corr_dr = corr_cost = 0.0
        
        # Compute R² scores
        try:
            r2_dr = r2_score(real_dr, pred_dr) if len(pred_dr) > 1 else 0.0
            r2_cost = r2_score(real_cost, pred_cost) if len(pred_cost) > 1 else 0.0
        except Exception as e:
            logger.warning(f"R² computation failed: {e}")
            r2_dr = r2_cost = 0.0
        
        # Compute regression slopes
        try:
            slope_dr, _, _, _, _ = stats.linregress(pred_dr, real_dr) if len(pred_dr) > 1 else (0.0, 0.0, 0.0, 0.0, 0.0)
            slope_cost, _, _, _, _ = stats.linregress(pred_cost, real_cost) if len(pred_cost) > 1 else (0.0, 0.0, 0.0, 0.0, 0.0)
        except Exception as e:
            logger.warning(f"Regression computation failed: {e}")
            slope_dr = slope_cost = 0.0
        
        # Compute RMSE
        rmse_dr = np.sqrt(np.mean((pred_dr - real_dr) ** 2))
        rmse_cost = np.sqrt(np.mean((pred_cost - real_cost) ** 2))
        
        # Check acceptance criteria: slope ∈ [0.9, 1.1] and R² ≥ 0.6
        acceptance_criteria_met = (
            0.9 <= slope_dr <= 1.1 and r2_dr >= 0.6 and
            0.9 <= slope_cost <= 1.1 and r2_cost >= 0.6
        )
        
        return OffPolicyReplayResult(
            correlation_delta_risk=corr_dr,
            correlation_cost=corr_cost,
            r2_delta_risk=r2_dr,
            r2_cost=r2_cost,
            slope_delta_risk=slope_dr,
            slope_cost=slope_cost,
            rmse_delta_risk=rmse_dr,
            rmse_cost=rmse_cost,
            n_samples=len(entries),
            acceptance_criteria_met=acceptance_criteria_met
        )
    
    def _create_empty_replay_result(self, n_samples: int) -> OffPolicyReplayResult:
        """Create empty replay result for insufficient data."""
        return OffPolicyReplayResult(
            correlation_delta_risk=0.0,
            correlation_cost=0.0,
            r2_delta_risk=0.0,
            r2_cost=0.0,
            slope_delta_risk=0.0,
            slope_cost=0.0,
            rmse_delta_risk=float('inf'),
            rmse_cost=float('inf'),
            n_samples=n_samples,
            acceptance_criteria_met=False
        )
    
    def clear_log(self) -> None:
        """Clear the replay log."""
        self.replay_log.clear()

class ProbeChoiceEntropyAnalyzer:
    """
    Analyzer for probe choice entropy dynamics and convergence behavior.
    
    Tracks entropy over probe-type distribution per decision step and detects
    convergence patterns and probe dithering.
    """
    
    def __init__(self, probe_types: Optional[List[str]] = None):
        self.probe_types = probe_types or ["lookahead", "sampling", "constraint", "heuristic"]
        self.probe_history: List[Dict[str, float]] = []  # History of probe type distributions
        self.entropy_history: List[float] = []
        self.timestamps: List[float] = []
        
    def update_probe_distribution(self, probe_counts: Dict[str, int], timestamp: float) -> float:
        """
        Update probe distribution and compute entropy.
        
        Args:
            probe_counts: Dictionary mapping probe types to counts
            timestamp: Timestamp for this measurement
            
        Returns:
            Entropy of current probe distribution
        """
        # Normalize to get probability distribution
        total_probes = sum(probe_counts.values())
        if total_probes == 0:
            # No probes - maximum entropy (uniform distribution)
            prob_dist = {pt: 1.0 / len(self.probe_types) for pt in self.probe_types}
            current_entropy = np.log(len(self.probe_types))
        else:
            prob_dist = {pt: probe_counts.get(pt, 0) / total_probes for pt in self.probe_types}
            # Compute entropy
            probs = np.array([prob_dist[pt] for pt in self.probe_types])
            probs = probs[probs > 0]  # Remove zero probabilities for entropy calculation
            current_entropy = entropy(probs, base=2) if len(probs) > 0 else 0.0
        
        self.probe_history.append(prob_dist)
        self.entropy_history.append(current_entropy)
        self.timestamps.append(timestamp)
        
        return current_entropy
    
    def analyze_convergence(self, 
                          window_size: int = 5, 
                          stability_threshold: float = 0.01) -> EntropyAnalysisResult:
        """
        Analyze entropy convergence patterns.
        
        Args:
            window_size: Window size for moving average convergence detection
            stability_threshold: Threshold for considering entropy stable
            
        Returns:
            EntropyAnalysisResult with convergence metrics
        """
        if len(self.entropy_history) < 2:
            return EntropyAnalysisResult(
                initial_entropy=0.0,
                final_entropy=0.0,
                entropy_trajectory=[],
                convergence_step=None,
                monotonicity_violations=0,
                max_entropy_increase=0.0,
                entropy_rate=0.0,
                converged=False
            )
        
        entropy_traj = np.array(self.entropy_history)
        initial_entropy = entropy_traj[0]
        final_entropy = entropy_traj[-1]
        
        # Detect convergence step (when entropy becomes stable)
        convergence_step = self._detect_convergence_step(entropy_traj, window_size, stability_threshold)
        
        # Analyze monotonicity (entropy should generally decrease)
        entropy_diffs = np.diff(entropy_traj)
        monotonicity_violations = np.sum(entropy_diffs > 0)
        max_entropy_increase = np.max(entropy_diffs) if len(entropy_diffs) > 0 else 0.0
        
        # Compute entropy decrease rate
        if len(entropy_traj) > 1:
            time_span = self.timestamps[-1] - self.timestamps[0]
            entropy_rate = (initial_entropy - final_entropy) / max(time_span, 1e-6)
        else:
            entropy_rate = 0.0
        
        # Determine if converged (≤1 monotonicity violation allowed)
        converged = (
            monotonicity_violations <= 1 and 
            convergence_step is not None and
            final_entropy < initial_entropy * 0.8  # At least 20% reduction
        )
        
        return EntropyAnalysisResult(
            initial_entropy=initial_entropy,
            final_entropy=final_entropy,
            entropy_trajectory=entropy_traj.tolist(),
            convergence_step=convergence_step,
            monotonicity_violations=int(monotonicity_violations),
            max_entropy_increase=float(max_entropy_increase),
            entropy_rate=entropy_rate,
            converged=converged
        )
    
    def _detect_convergence_step(self, 
                                entropy_traj: np.ndarray, 
                                window_size: int, 
                                threshold: float) -> Optional[int]:
        """Detect the step where entropy converged to stable value."""
        if len(entropy_traj) < window_size * 2:
            return None
        
        # Use moving window to detect stability
        for i in range(window_size, len(entropy_traj) - window_size):
            window = entropy_traj[i:i + window_size]
            if np.std(window) < threshold:
                return i
        
        return None
    
    def reset(self) -> None:
        """Reset entropy analysis state."""
        self.probe_history.clear()
        self.entropy_history.clear()
        self.timestamps.clear()

class SchedulerMicrobenchmarkSuite:
    """
    Comprehensive scheduler microbenchmark suite with off-policy replay validation.
    
    Provides isolated performance measurement of scheduler capability independent
    of environment noise through replay evaluation and entropy analysis.
    """
    
    def __init__(self, 
                 voi_calibrator: Optional[VOICalibrator] = None,
                 risk_config: Optional[RiskConfig] = None):
        self.voi_calibrator = voi_calibrator or VOICalibrator()
        self.replay_evaluator = OffPolicyReplayEvaluator(risk_config)
        self.entropy_analyzer = ProbeChoiceEntropyAnalyzer()
        self.results_cache: Dict[str, SchedulerPerformanceMetrics] = {}
        
    def run_microbenchmark(self, 
                          scheduler_fn: Callable,
                          golden_dataset: List[Dict[str, Any]],
                          domain: str,
                          template: str,
                          noise_regime: str) -> SchedulerPerformanceMetrics:
        """
        Run comprehensive scheduler microbenchmark on golden dataset.
        
        Args:
            scheduler_fn: Scheduler function to evaluate
            golden_dataset: List of golden test cases with belief states and outcomes
            domain: Problem domain (hanoi, blocks, arithmetic)
            template: Template type (numeric, symbolic, blocks, combo)
            noise_regime: Noise regime (none, mild, heavy)
            
        Returns:
            SchedulerPerformanceMetrics with comprehensive evaluation results
        """
        logger.info(f"Running scheduler microbenchmark: {domain}/{template}/{noise_regime}")
        
        start_time = time.time()
        self.replay_evaluator.clear_log()
        self.entropy_analyzer.reset()
        
        # Process golden dataset through scheduler
        voi_predictions = []
        voi_true_values = []
        probe_efficiencies = []
        probe_counts = defaultdict(int)
        
        for i, test_case in enumerate(golden_dataset):
            belief_state = test_case['belief_state']
            action_slate = test_case['action_slate']
            ground_truth = test_case['ground_truth']
            
            # Run scheduler on fixed action slate
            try:
                scheduler_result = scheduler_fn(belief_state, action_slate)
                
                # Extract scheduler predictions
                predicted_voi = scheduler_result.get('voi_prediction', 0.0)
                predicted_delta_risk = scheduler_result.get('delta_risk_prediction', 0.0)
                predicted_cost = scheduler_result.get('cost_prediction', 1.0)
                chosen_action = scheduler_result.get('chosen_action', action_slate[0] if action_slate else {})
                
                # Log replay entry
                replay_entry = ReplayLogEntry(
                    step_id=f"{domain}_{template}_{noise_regime}_{i}",
                    timestamp=time.time(),
                    belief_state=belief_state,
                    action_slate=action_slate,
                    chosen_action=chosen_action,
                    predicted_delta_risk=predicted_delta_risk,
                    predicted_cost=predicted_cost,
                    predicted_voi=predicted_voi,
                    realized_delta_risk=ground_truth.get('delta_risk', 0.0),
                    realized_cost=ground_truth.get('cost', 1.0),
                    environment_context=ground_truth.get('environment_context', {}),
                    probe_type=ground_truth.get('probe_type')
                )
                
                self.replay_evaluator.log_decision(replay_entry)
                
                # Collect VOI data
                voi_predictions.append(predicted_voi)
                voi_true_values.append(ground_truth.get('voi_true', 0.0))
                
                # Track probe types and efficiency
                if ground_truth.get('is_probe', False):
                    probe_type = ground_truth.get('probe_type', 'unknown')
                    probe_counts[probe_type] += 1
                    
                    # Calculate probe efficiency (ΔRisk/cost)
                    if predicted_cost > 0:
                        efficiency = predicted_delta_risk / predicted_cost
                        probe_efficiencies.append(efficiency)
                
                # Update entropy analysis
                current_entropy = self.entropy_analyzer.update_probe_distribution(
                    dict(probe_counts), time.time()
                )
                
            except Exception as e:
                logger.warning(f"Scheduler evaluation failed for case {i}: {e}")
                continue
        
        # Compute off-policy replay results
        replay_result = self.replay_evaluator.evaluate_replay_correlation()
        
        # Analyze entropy convergence
        entropy_result = self.entropy_analyzer.analyze_convergence()
        
        # Calibrate VOI predictions
        calibration_result = None
        if len(voi_predictions) >= 10:
            try:
                voi_pred_arr = np.array(voi_predictions)
                voi_true_arr = np.array(voi_true_values)
                calibration_result = self.voi_calibrator.calibrate_regime(
                    voi_pred_arr, voi_true_arr, f"{domain}_{template}_{noise_regime}"
                )
            except Exception as e:
                logger.warning(f"VOI calibration failed: {e}")
        
        # Compute additional metrics
        voi_accuracy = self._compute_voi_prediction_accuracy(voi_predictions, voi_true_values)
        probe_efficiency = np.mean(probe_efficiencies) if probe_efficiencies else 0.0
        convergence_time = (time.time() - start_time) * 1000
        
        # Statistical significance tests
        statistical_significance = self._compute_statistical_tests(
            replay_result, entropy_result, voi_predictions, voi_true_values
        )
        
        # Package results
        performance_metrics = SchedulerPerformanceMetrics(
            off_policy_replay=replay_result,
            entropy_analysis=entropy_result,
            calibration_result=calibration_result,
            voi_prediction_accuracy=voi_accuracy,
            probe_efficiency=probe_efficiency,
            convergence_time_ms=convergence_time,
            statistical_significance=statistical_significance,
            domain=domain,
            template=template,
            noise_regime=noise_regime
        )
        
        # Cache results
        cache_key = f"{domain}_{template}_{noise_regime}"
        self.results_cache[cache_key] = performance_metrics
        
        logger.info(f"Microbenchmark completed: {cache_key} "
                   f"(replay_acc={replay_result.acceptance_criteria_met}, "
                   f"entropy_conv={entropy_result.converged})")
        
        return performance_metrics
    
    def _compute_voi_prediction_accuracy(self, 
                                       predictions: List[float], 
                                       true_values: List[float]) -> float:
        """Compute VOI prediction accuracy as correlation coefficient."""
        if len(predictions) < 2 or len(true_values) < 2:
            return 0.0
        
        try:
            corr, _ = pearsonr(predictions, true_values)
            return corr if not np.isnan(corr) else 0.0
        except Exception:
            return 0.0
    
    def _compute_statistical_tests(self, 
                                 replay_result: OffPolicyReplayResult,
                                 entropy_result: EntropyAnalysisResult,
                                 voi_predictions: List[float],
                                 voi_true_values: List[float]) -> Dict[str, float]:
        """Compute statistical significance tests."""
        tests = {}
        
        # Test for correlation significance
        if replay_result.n_samples >= 10:
            # Pearson correlation test for ΔRisk prediction
            try:
                _, p_value = pearsonr(
                    [e.predicted_delta_risk for e in self.replay_evaluator.replay_log],
                    [e.realized_delta_risk for e in self.replay_evaluator.replay_log]
                )
                tests['delta_risk_correlation_p_value'] = p_value
            except Exception:
                tests['delta_risk_correlation_p_value'] = 1.0
        
        # Test for entropy convergence significance
        if len(entropy_result.entropy_trajectory) >= 5:
            # Mann-Kendall trend test for entropy decrease
            entropy_traj = np.array(entropy_result.entropy_trajectory)
            try:
                from scipy.stats import kendalltau
                tau, p_value = kendalltau(np.arange(len(entropy_traj)), entropy_traj)
                tests['entropy_trend_p_value'] = p_value
            except Exception:
                tests['entropy_trend_p_value'] = 1.0
        
        # Test for VOI prediction significance
        if len(voi_predictions) >= 10:
            try:
                _, p_value = pearsonr(voi_predictions, voi_true_values)
                tests['voi_prediction_p_value'] = p_value
            except Exception:
                tests['voi_prediction_p_value'] = 1.0
        
        return tests
    
    def generate_benchmark_report(self, 
                                output_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate comprehensive benchmark report.
        
        Args:
            output_path: Optional path to save JSON report
            
        Returns:
            Dictionary containing full benchmark report
        """
        report = {
            'timestamp': time.time(),
            'summary': self._generate_summary_stats(),
            'detailed_results': {
                key: metrics.to_dict() 
                for key, metrics in self.results_cache.items()
            },
            'cross_domain_analysis': self._generate_cross_domain_analysis(),
            'acceptance_criteria_summary': self._generate_acceptance_summary()
        }
        
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, 'w') as f:
                json.dump(report, f, indent=2)
            logger.info(f"Benchmark report saved to {output_path}")
        
        return report
    
    def _generate_summary_stats(self) -> Dict[str, Any]:
        """Generate summary statistics across all benchmarks."""
        if not self.results_cache:
            return {'status': 'no_benchmarks_run'}
        
        all_results = list(self.results_cache.values())
        
        # Aggregate metrics
        replay_acceptance_rates = [r.off_policy_replay.acceptance_criteria_met for r in all_results]
        entropy_convergence_rates = [r.entropy_analysis.converged for r in all_results]
        voi_accuracies = [r.voi_prediction_accuracy for r in all_results]
        probe_efficiencies = [r.probe_efficiency for r in all_results]
        
        return {
            'total_benchmarks': len(all_results),
            'replay_acceptance_rate': np.mean(replay_acceptance_rates),
            'entropy_convergence_rate': np.mean(entropy_convergence_rates),
            'mean_voi_accuracy': np.mean(voi_accuracies),
            'mean_probe_efficiency': np.mean(probe_efficiencies),
            'domains_tested': list(set(r.domain for r in all_results)),
            'templates_tested': list(set(r.template for r in all_results)),
            'noise_regimes_tested': list(set(r.noise_regime for r in all_results))
        }
    
    def _generate_cross_domain_analysis(self) -> Dict[str, Any]:
        """Generate cross-domain analysis of scheduler performance."""
        if not self.results_cache:
            return {}
        
        # Group by domain, template, and noise regime
        by_domain = defaultdict(list)
        by_template = defaultdict(list)
        by_noise = defaultdict(list)
        
        for key, metrics in self.results_cache.items():
            by_domain[metrics.domain].append(metrics)
            by_template[metrics.template].append(metrics)
            by_noise[metrics.noise_regime].append(metrics)
        
        analysis = {}
        
        # Domain analysis
        for domain, results in by_domain.items():
            voi_accs = [r.voi_prediction_accuracy for r in results]
            replay_accs = [r.off_policy_replay.acceptance_criteria_met for r in results]
            analysis[f'domain_{domain}'] = {
                'mean_voi_accuracy': np.mean(voi_accs),
                'replay_acceptance_rate': np.mean(replay_accs),
                'n_benchmarks': len(results)
            }
        
        # Template analysis
        for template, results in by_template.items():
            voi_accs = [r.voi_prediction_accuracy for r in results]
            entropy_convs = [r.entropy_analysis.converged for r in results]
            analysis[f'template_{template}'] = {
                'mean_voi_accuracy': np.mean(voi_accs),
                'entropy_convergence_rate': np.mean(entropy_convs),
                'n_benchmarks': len(results)
            }
        
        # Noise regime analysis
        for noise, results in by_noise.items():
            probe_effs = [r.probe_efficiency for r in results]
            analysis[f'noise_{noise}'] = {
                'mean_probe_efficiency': np.mean(probe_effs),
                'n_benchmarks': len(results)
            }
        
        return analysis
    
    def _generate_acceptance_summary(self) -> Dict[str, Any]:
        """Generate summary of acceptance criteria compliance."""
        if not self.results_cache:
            return {'status': 'no_data'}
        
        total = len(self.results_cache)
        replay_passed = sum(
            1 for r in self.results_cache.values() 
            if r.off_policy_replay.acceptance_criteria_met
        )
        entropy_passed = sum(
            1 for r in self.results_cache.values() 
            if r.entropy_analysis.converged
        )
        
        return {
            'total_benchmarks': total,
            'replay_criteria_passed': replay_passed,
            'replay_criteria_pass_rate': replay_passed / total if total > 0 else 0,
            'entropy_criteria_passed': entropy_passed,
            'entropy_criteria_pass_rate': entropy_passed / total if total > 0 else 0,
            'overall_pass_rate': min(replay_passed, entropy_passed) / total if total > 0 else 0
        }

def create_scheduler_microbenchmark_suite(config_path: Optional[str] = None) -> SchedulerMicrobenchmarkSuite:
    """
    Factory function to create scheduler microbenchmark suite.
    
    Args:
        config_path: Optional path to configuration file
        
    Returns:
        Configured SchedulerMicrobenchmarkSuite instance
    """
    # Load configuration if provided
    if config_path and Path(config_path).exists():
        # TODO: Load specific configuration from YAML
        pass
    
    # Create VOI calibrator
    voi_calibrator = VOICalibrator()
    
    # Create benchmark suite
    suite = SchedulerMicrobenchmarkSuite(voi_calibrator=voi_calibrator)
    
    logger.info("Scheduler microbenchmark suite created")
    return suite

if __name__ == "__main__":
    # Example usage and testing
    import argparse
    
    parser = argparse.ArgumentParser(description="Run scheduler microbenchmarks")
    parser.add_argument('--golden-dataset', required=True, help='Path to golden dataset JSON')
    parser.add_argument('--output-report', default='scheduler_benchmark_report.json', 
                       help='Output path for benchmark report')
    parser.add_argument('--domain', default='hanoi', help='Problem domain')
    parser.add_argument('--template', default='numeric', help='Template type')
    parser.add_argument('--noise-regime', default='none', help='Noise regime')
    
    args = parser.parse_args()
    
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Load golden dataset
    with open(args.golden_dataset, 'r') as f:
        golden_dataset = json.load(f)
    
    # Create benchmark suite
    suite = create_scheduler_microbenchmark_suite()
    
    # Mock scheduler function for demonstration
    def mock_scheduler(belief_state, action_slate):
        """Mock scheduler function for testing."""
        import random
        return {
            'voi_prediction': random.uniform(-0.1, 0.1),
            'delta_risk_prediction': random.uniform(-0.05, 0.05),
            'cost_prediction': random.uniform(0.5, 2.0),
            'chosen_action': action_slate[0] if action_slate else {}
        }
    
    # Run microbenchmark
    results = suite.run_microbenchmark(
        scheduler_fn=mock_scheduler,
        golden_dataset=golden_dataset,
        domain=args.domain,
        template=args.template,
        noise_regime=args.noise_regime
    )
    
    # Generate and save report
    report = suite.generate_benchmark_report(args.output_report)
    
    print("Scheduler microbenchmark completed!")
    print(f"Off-policy replay acceptance: {results.off_policy_replay.acceptance_criteria_met}")
    print(f"Entropy convergence: {results.entropy_analysis.converged}")
    print(f"VOI prediction accuracy: {results.voi_prediction_accuracy:.3f}")
    print(f"Report saved to: {args.output_report}")