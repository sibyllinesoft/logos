"""
Enhanced Metrics System for LRM V4 - Noise Regime Tracking
Extends existing evaluation metrics with noise regime awareness and calibration metrics
"""

import time
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
import numpy as np
import logging

logger = logging.getLogger(__name__)

@dataclass
class NoiseRegimeStats:
    """Statistics for a specific noise regime."""
    regime_name: str
    total_episodes: int = 0
    total_steps: int = 0
    success_count: int = 0
    timeout_count: int = 0
    fail_count: int = 0
    voi_predictions: List[float] = None
    voi_true_values: List[float] = None
    brier_scores: List[float] = None
    
    def __post_init__(self):
        if self.voi_predictions is None:
            self.voi_predictions = []
        if self.voi_true_values is None:
            self.voi_true_values = []
        if self.brier_scores is None:
            self.brier_scores = []
    
    @property
    def success_rate(self) -> float:
        return self.success_count / max(self.total_episodes, 1)
    
    @property
    def timeout_rate(self) -> float:
        return self.timeout_count / max(self.total_steps, 1)
    
    @property
    def fail_rate(self) -> float:
        return self.fail_count / max(self.total_steps, 1)
    
    @property
    def avg_voi_hat(self) -> float:
        return np.mean(self.voi_predictions) if self.voi_predictions else 0.0
    
    @property
    def avg_voi_true(self) -> float:
        return np.mean(self.voi_true_values) if self.voi_true_values else 0.0
    
    @property
    def avg_brier(self) -> float:
        return np.mean(self.brier_scores) if self.brier_scores else 0.0

class V4MetricsTracker:
    """
    Enhanced metrics tracker for LRM V4 evaluation.
    
    Extends standard evaluation metrics with:
    - Per-regime performance tracking
    - Epistemic action effectiveness monitoring
    - Calibration metrics (Brier/ECE)
    - Oracle failure/timeout tracking
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.regime_stats: Dict[str, NoiseRegimeStats] = {}
        self.step_metrics_v4: List[Dict[str, Any]] = []
        self.episode_metrics_v4: List[Dict[str, Any]] = []
        self.start_time = time.time()
        
        # Initialize regime stats
        noise_mix = config.get('env', {}).get('noise_regime_eval_mix', {})
        for regime in noise_mix.keys():
            self.regime_stats[regime] = NoiseRegimeStats(regime_name=regime)
    
    def record_step_v4(self, base_step_metric: Dict[str, Any], 
                      noise_regime: str,
                      observe_status: str = "ok",
                      voi_hat: float = 0.0,
                      voi_true: float = 0.0,
                      epistemic_used: bool = False,
                      calibrated: bool = True) -> Dict[str, Any]:
        """
        Record V4-enhanced step metrics.
        
        Args:
            base_step_metric: Standard step metrics from evaluation
            noise_regime: Current noise regime ("none", "mild", "heavy")
            observe_status: Oracle result status ("ok", "fail", "timeout", "discarded")
            voi_hat: Predicted VOI value
            voi_true: True VOI value
            epistemic_used: Whether epistemic action was taken
            calibrated: Whether prediction was well-calibrated
            
        Returns:
            Enhanced step metric dictionary
        """
        # Calculate Brier score for this prediction
        beneficial_predicted = voi_hat > 0
        beneficial_true = voi_true > 0
        brier = (float(beneficial_predicted) - float(beneficial_true)) ** 2
        
        # Enhanced step metric
        enhanced_metric = {
            **base_step_metric,
            # V4 noise-specific fields
            "noise_regime": noise_regime,
            "observe_status": observe_status,
            "voi_hat": voi_hat,
            "voi_true": voi_true,
            "brier": brier,
            "calibrated": calibrated,
            "epistemic_used": epistemic_used
        }
        
        # Update regime stats
        if noise_regime in self.regime_stats:
            regime_stats = self.regime_stats[noise_regime]
            regime_stats.total_steps += 1
            
            if epistemic_used:
                regime_stats.voi_predictions.append(voi_hat)
                regime_stats.voi_true_values.append(voi_true)
                regime_stats.brier_scores.append(brier)
            
            if observe_status == "timeout":
                regime_stats.timeout_count += 1
            elif observe_status == "fail":
                regime_stats.fail_count += 1
        
        self.step_metrics_v4.append(enhanced_metric)
        return enhanced_metric
    
    def record_episode_v4(self, base_episode_metric: Dict[str, Any],
                         noise_regime: str,
                         epistemics_used: int = 0,
                         timeouts: int = 0,
                         fails: int = 0) -> Dict[str, Any]:
        """
        Record V4-enhanced episode metrics.
        
        Args:
            base_episode_metric: Standard episode metrics
            noise_regime: Dominant noise regime for episode
            epistemics_used: Number of epistemic actions taken
            timeouts: Number of oracle timeouts
            fails: Number of oracle failures
            
        Returns:
            Enhanced episode metric dictionary
        """
        # Calculate per-episode aggregates
        episode_steps = [s for s in self.step_metrics_v4 
                        if s['episode_id'] == base_episode_metric['episode_id']]
        
        avg_voi_hat = np.mean([s['voi_hat'] for s in episode_steps if s['epistemic_used']]) if episode_steps else 0.0
        avg_voi_true = np.mean([s['voi_true'] for s in episode_steps if s['epistemic_used']]) if episode_steps else 0.0
        
        enhanced_metric = {
            **base_episode_metric,
            # V4 episode-specific fields  
            "dominant_noise_regime": noise_regime,
            "avg_voi_hat": avg_voi_hat,
            "avg_voi_true": avg_voi_true,
            "epistemics_used": epistemics_used,
            "timeouts": timeouts,
            "fails": fails
        }
        
        # Update regime episode stats
        if noise_regime in self.regime_stats:
            regime_stats = self.regime_stats[noise_regime]
            regime_stats.total_episodes += 1
            if base_episode_metric.get('success', False):
                regime_stats.success_count += 1
        
        self.episode_metrics_v4.append(enhanced_metric)
        return enhanced_metric
    
    def compute_calibration_metrics(self, regime: Optional[str] = None) -> Dict[str, float]:
        """
        Compute calibration metrics (Brier, ECE) for specified regime or overall.
        
        Args:
            regime: Specific regime to analyze, or None for overall
            
        Returns:
            Dictionary with calibration metrics
        """
        if regime:
            steps = [s for s in self.step_metrics_v4 if s['noise_regime'] == regime]
        else:
            steps = self.step_metrics_v4
        
        if not steps:
            return {"brier": 0.0, "ece": 0.0, "coverage_95": 0.0}
        
        # Extract predictions and true values
        voi_hats = [s['voi_hat'] for s in steps if s['epistemic_used']]
        voi_trues = [s['voi_true'] for s in steps if s['epistemic_used']]
        
        if not voi_hats:
            return {"brier": 0.0, "ece": 0.0, "coverage_95": 0.0}
        
        voi_hats = np.array(voi_hats)
        voi_trues = np.array(voi_trues)
        
        # Convert to binary classification
        prob_predictions = 1.0 / (1.0 + np.exp(-voi_hats))  # Sigmoid
        binary_true = (voi_trues > 0).astype(float)
        
        # Brier score
        brier = np.mean((prob_predictions - binary_true) ** 2)
        
        # Expected Calibration Error (ECE)
        ece = self._compute_ece(prob_predictions, binary_true)
        
        # 95% Confidence Interval Coverage
        coverage_95 = self._compute_coverage(voi_hats, voi_trues, confidence=0.95)
        
        return {
            "brier": brier,
            "ece": ece,
            "coverage_95": coverage_95
        }
    
    def _compute_ece(self, prob_predictions: np.ndarray, binary_true: np.ndarray, n_bins: int = 10) -> float:
        """Compute Expected Calibration Error."""
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0.0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (prob_predictions > bin_lower) & (prob_predictions <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = binary_true[in_bin].mean()
                avg_confidence_in_bin = prob_predictions[in_bin].mean()
                ece += prop_in_bin * abs(avg_confidence_in_bin - accuracy_in_bin)
        
        return ece
    
    def _compute_coverage(self, predictions: np.ndarray, true_values: np.ndarray, 
                         confidence: float = 0.95) -> float:
        """
        Compute confidence interval coverage.
        
        For VOI predictions, this estimates whether the confidence intervals
        contain the true values at the expected rate.
        """
        # Simple implementation: assume Gaussian predictive distribution
        # In practice, this would use the actual predictive uncertainty
        pred_std = np.std(predictions - true_values)
        z_score = 1.96 if confidence == 0.95 else 2.576  # 95% or 99%
        
        # Count how many true values fall within predicted intervals
        in_interval = np.abs(predictions - true_values) <= z_score * pred_std
        return np.mean(in_interval)
    
    def get_regime_summary(self) -> Dict[str, Any]:
        """Get summary statistics by noise regime."""
        summary = {}
        
        for regime, stats in self.regime_stats.items():
            regime_calibration = self.compute_calibration_metrics(regime)
            
            summary[regime] = {
                "episodes": stats.total_episodes,
                "success_rate": stats.success_rate,
                "timeout_rate": stats.timeout_rate,  
                "fail_rate": stats.fail_rate,
                "avg_voi_hat": stats.avg_voi_hat,
                "avg_voi_true": stats.avg_voi_true,
                "brier_score": regime_calibration["brier"],
                "ece_score": regime_calibration["ece"],
                "coverage_95": regime_calibration["coverage_95"]
            }
        
        return summary
    
    def get_overall_summary(self) -> Dict[str, Any]:
        """Get overall summary across all regimes."""
        total_episodes = sum(stats.total_episodes for stats in self.regime_stats.values())
        total_successes = sum(stats.success_count for stats in self.regime_stats.values())
        
        overall_calibration = self.compute_calibration_metrics()
        
        # Epistemic efficiency calculation
        epistemic_steps = [s for s in self.step_metrics_v4 if s['epistemic_used']]
        if epistemic_steps:
            delta_risks = [s.get('delta_risk', 0) for s in epistemic_steps]
            time_costs = [s.get('cost', {}).get('dt_ms', 1) for s in epistemic_steps]
            epistemic_efficiency = np.mean([dr/max(tc, 1) for dr, tc in zip(delta_risks, time_costs)])
            median_epistemics = np.median([e['epistemics_used'] for e in self.episode_metrics_v4])
        else:
            epistemic_efficiency = 0.0
            median_epistemics = 0.0
        
        return {
            "total_episodes": total_episodes,
            "overall_success_rate": total_successes / max(total_episodes, 1),
            "epistemic_efficiency": epistemic_efficiency,
            "median_epistemics": median_epistemics,
            "overall_brier": overall_calibration["brier"],
            "overall_ece": overall_calibration["ece"],
            "overall_coverage_95": overall_calibration["coverage_95"],
            "evaluation_time_seconds": time.time() - self.start_time
        }
    
    def generate_v4_report(self) -> Dict[str, Any]:
        """Generate comprehensive V4 evaluation report."""
        regime_summary = self.get_regime_summary()
        overall_summary = self.get_overall_summary()
        
        # Gate validation
        gates = self.config.get('gates', {})
        gate_results = self._validate_gates(overall_summary, regime_summary, gates)
        
        report = {
            "version": "V4",
            "timestamp": time.time(),
            "config_summary": {
                "total_episodes": self.config.get('env', {}).get('episodes', 0),
                "domains": self.config.get('env', {}).get('domains', []),
                "noise_regime_mix": self.config.get('env', {}).get('noise_regime_eval_mix', {})
            },
            "overall_metrics": overall_summary,
            "per_regime_metrics": regime_summary,
            "gate_validation": gate_results,
            "raw_data_counts": {
                "step_metrics": len(self.step_metrics_v4),
                "episode_metrics": len(self.episode_metrics_v4)
            }
        }
        
        return report
    
    def _validate_gates(self, overall: Dict[str, Any], 
                       per_regime: Dict[str, Any], 
                       gates: Dict[str, Any]) -> Dict[str, Any]:
        """Validate against V4 acceptance gates."""
        results = {}
        
        # Success threshold
        if 'success_threshold' in gates:
            threshold = gates['success_threshold']
            actual = overall['overall_success_rate']
            results['success_threshold'] = {
                'threshold': threshold,
                'actual': actual,
                'pass': actual >= threshold
            }
        
        # Brier score threshold
        if 'brier_max' in gates:
            threshold = gates['brier_max']
            actual = overall['overall_brier']
            results['brier_max'] = {
                'threshold': threshold,
                'actual': actual,
                'pass': actual <= threshold
            }
        
        # ECE threshold
        if 'ece_max' in gates:
            threshold = gates['ece_max']
            actual = overall['overall_ece']
            results['ece_max'] = {
                'threshold': threshold,
                'actual': actual,
                'pass': actual <= threshold
            }
        
        # Coverage range
        if 'ci_95_coverage_range' in gates:
            range_min, range_max = gates['ci_95_coverage_range']
            actual = overall['overall_coverage_95']
            results['ci_95_coverage'] = {
                'range': [range_min, range_max],
                'actual': actual,
                'pass': range_min <= actual <= range_max
            }
        
        # Epistemic efficiency
        if 'epistemic_efficiency_min' in gates:
            threshold = gates['epistemic_efficiency_min']
            actual = overall['epistemic_efficiency']
            results['epistemic_efficiency'] = {
                'threshold': threshold,
                'actual': actual,
                'pass': actual >= threshold
            }
        
        # Overall pass/fail
        all_passed = all(result.get('pass', True) for result in results.values())
        results['overall_pass'] = all_passed
        
        return results

if __name__ == "__main__":
    # Test V4 metrics tracker
    config = {
        'env': {
            'episodes': 100,
            'domains': ['hanoi', 'blocks', 'arith'],
            'noise_regime_eval_mix': {"none": 0.33, "mild": 0.34, "heavy": 0.33}
        },
        'gates': {
            'success_threshold': 0.74,
            'brier_max': 0.12,
            'ece_max': 0.03,
            'epistemic_efficiency_min': 0.04,
            'ci_95_coverage_range': [0.92, 0.98]
        }
    }
    
    tracker = V4MetricsTracker(config)
    
    # Simulate some step metrics
    for i in range(10):
        regime = ["none", "mild", "heavy"][i % 3]
        base_step = {
            'episode_id': f"test_{i//3}",
            'domain': 'hanoi',
            'step': i % 3,
            'delta_risk': 0.1,
            'cost': {'dt_ms': 5.0}
        }
        
        tracker.record_step_v4(
            base_step, 
            noise_regime=regime,
            voi_hat=0.05 + np.random.normal(0, 0.02),
            voi_true=0.04 + np.random.normal(0, 0.01),
            epistemic_used=True
        )
    
    # Generate report
    report = tracker.generate_v4_report()
    print("V4 Metrics Report:")
    print(f"Overall success rate: {report['overall_metrics']['overall_success_rate']:.3f}")
    print(f"Overall Brier: {report['overall_metrics']['overall_brier']:.4f}")
    print(f"Gate validation: {report['gate_validation']['overall_pass']}")
    
    print("\nV4 metrics tracker tests completed!")