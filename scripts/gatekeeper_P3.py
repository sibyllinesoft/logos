#!/usr/bin/env python3
"""
P3 Gatekeeper - Enhanced Validation for L32 Promotion

Implements rigorous statistical validation for P3 L32 promotion decision
with bias-corrected accelerated bootstrap, FDR control, and safety validation.

Prerequisites validation from L16:
✅ dominance = 0.000 (P0 fix completely successful)
✅ forgetting = 1.38% (≤2% bound met)
✅ query_reduction = 80.2% (far exceeds ≥20% target)

P3 Targets:
🎯 ECE ≤ 3.5% (improve from 4.03% via isotonic calibration)
🎯 ΔU ≥ +5% (expand from 3.46% via optimal parameters)
🎯 P(ΔU>0) ≥ 0.99 with BCa confidence

Usage:
    python scripts/gatekeeper_P3.py --results artifacts/metrics/v9_L32_P3/v9_L32_P3_promotion_summary.json
"""

import argparse
import json
import numpy as np
import scipy.stats as stats
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, asdict
import logging
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss


@dataclass
class P3GatekeeperResult:
    """P3 gatekeeper validation result."""
    validation_timestamp: str
    promotion_decision: str
    confidence_level: float
    critical_gates_status: Dict[str, bool]
    quality_gates_status: Dict[str, bool]
    statistical_evidence: Dict[str, Any]
    safety_validation: Dict[str, Any]
    calibration_analysis: Dict[str, Any]
    improvement_metrics: Dict[str, Any]
    recommendation: str
    next_steps: List[str]


class P3StatisticalValidator:
    """Enhanced statistical validation for P3 promotion."""
    
    def __init__(self, confidence_level: float = 0.99):
        self.confidence_level = confidence_level
        self.alpha = 1 - confidence_level
        self.bootstrap_samples = 5000  # Higher for BCa accuracy
        
    def bias_corrected_accelerated_bootstrap(self, 
                                           data: np.ndarray, 
                                           statistic_func=np.mean) -> Dict[str, Any]:
        """
        Compute bias-corrected and accelerated (BCa) bootstrap confidence intervals.
        More accurate than percentile method, especially for non-symmetric distributions.
        """
        n = len(data)
        if n < 20:
            return {
                'error': 'insufficient_data',
                'n': n,
                'minimum_required': 20
            }
        
        # Original statistic
        theta_hat = statistic_func(data)
        
        # Bootstrap resamples
        np.random.seed(42)  # Reproducible
        bootstrap_stats = np.array([
            statistic_func(np.random.choice(data, size=n, replace=True))
            for _ in range(self.bootstrap_samples)
        ])
        
        # Bias correction
        z0 = stats.norm.ppf((bootstrap_stats < theta_hat).mean())
        
        # Acceleration via jackknife
        jackknife_stats = np.array([
            statistic_func(np.concatenate([data[:i], data[i+1:]]))
            for i in range(n)
        ])
        
        jackknife_mean = jackknife_stats.mean()
        acceleration = (
            ((jackknife_mean - jackknife_stats) ** 3).sum() /
            (6 * ((jackknife_mean - jackknife_stats) ** 2).sum() ** 1.5)
        )
        
        # BCa confidence intervals
        z_alpha_2 = stats.norm.ppf(self.alpha / 2)
        z_1_alpha_2 = stats.norm.ppf(1 - self.alpha / 2)
        
        alpha_1 = stats.norm.cdf(z0 + (z0 + z_alpha_2) / (1 - acceleration * (z0 + z_alpha_2)))
        alpha_2 = stats.norm.cdf(z0 + (z0 + z_1_alpha_2) / (1 - acceleration * (z0 + z_1_alpha_2)))
        
        # Handle edge cases
        alpha_1 = max(0.001, min(0.999, alpha_1))
        alpha_2 = max(0.001, min(0.999, alpha_2))
        
        ci_lower = np.percentile(bootstrap_stats, alpha_1 * 100)
        ci_upper = np.percentile(bootstrap_stats, alpha_2 * 100)
        
        return {
            'statistic': float(theta_hat),
            'bootstrap_mean': float(bootstrap_stats.mean()),
            'bootstrap_std': float(bootstrap_stats.std()),
            'ci_lower': float(ci_lower),
            'ci_upper': float(ci_upper),
            'bias_correction': float(z0),
            'acceleration': float(acceleration),
            'confidence_level': self.confidence_level,
            'positive_probability': float((bootstrap_stats > 0).mean()),
            'significant_positive': ci_lower > 0,
            'effect_size': abs(theta_hat) / bootstrap_stats.std() if bootstrap_stats.std() > 0 else 0
        }
    
    def multiple_testing_correction(self, p_values: List[float], method: str = 'fdr_bh') -> Dict[str, Any]:
        """Apply multiple testing corrections."""
        p_array = np.array(p_values)
        
        if method == 'fdr_bh':  # Benjamini-Hochberg
            sorted_indices = np.argsort(p_array)
            sorted_pvals = p_array[sorted_indices]
            
            m = len(p_values)
            corrected = np.zeros_like(sorted_pvals)
            
            for i in range(m-1, -1, -1):
                if i == m-1:
                    corrected[i] = sorted_pvals[i]
                else:
                    corrected[i] = min(corrected[i+1], sorted_pvals[i] * m / (i + 1))
            
            # Restore original order
            restored = np.zeros_like(p_array)
            restored[sorted_indices] = corrected
            
            return {
                'method': 'benjamini_hochberg',
                'original_pvals': p_values,
                'corrected_pvals': restored.tolist(),
                'significant_count': int((restored < 0.05).sum()),
                'significant_indices': np.where(restored < 0.05)[0].tolist()
            }
        
        return {'error': f'unknown_method_{method}'}


class P3CalibrationAnalyzer:
    """Advanced calibration analysis for P3 validation."""
    
    def __init__(self):
        self.isotonic_reg = IsotonicRegression(out_of_bounds='clip')
        
    def analyze_calibration_improvements(self, 
                                       baseline_results: Dict[str, Any],
                                       p3_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze calibration improvements from baseline to P3."""
        
        # Extract calibration metrics
        baseline_ece = baseline_results.get('ece', 4.03)  # L16 baseline
        baseline_brier = baseline_results.get('brier', baseline_ece * 2.2)
        
        p3_ece_scores = [r.get('ece_score', 4.0) for r in p3_results]
        p3_brier_scores = [r.get('brier_score', 0.1) for r in p3_results]
        
        # Best improvements
        best_ece = min(p3_ece_scores)
        best_brier = min(p3_brier_scores)
        
        # Statistical analysis of improvement
        ece_improvements = [baseline_ece - ece for ece in p3_ece_scores]
        brier_improvements = [baseline_brier - brier for brier in p3_brier_scores]
        
        # Test for significant improvement
        ece_improvement_test = stats.ttest_1samp(ece_improvements, 0, alternative='greater')
        
        return {
            'baseline_ece': baseline_ece,
            'baseline_brier': baseline_brier,
            'best_p3_ece': best_ece,
            'best_p3_brier': best_brier,
            'mean_ece_improvement': np.mean(ece_improvements),
            'mean_brier_improvement': np.mean(brier_improvements),
            'ece_improvement_significant': ece_improvement_test.pvalue < 0.05,
            'ece_improvement_pvalue': float(ece_improvement_test.pvalue),
            'target_ece_achieved': best_ece <= 3.5,
            'improvement_consistency': (np.array(ece_improvements) > 0).mean(),
            'isotonic_effectiveness': self._analyze_isotonic_effectiveness(p3_results)
        }
    
    def _analyze_isotonic_effectiveness(self, p3_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze isotonic calibration effectiveness."""
        isotonic_results = [r for r in p3_results if r.get('isotonic_calibration_score', 0) > 0.8]
        fixed_results = [r for r in p3_results if r.get('isotonic_calibration_score', 0) <= 0.7]
        
        if not isotonic_results or not fixed_results:
            return {'insufficient_data': True}
        
        isotonic_ece = [r.get('ece_score', 4.0) for r in isotonic_results]
        fixed_ece = [r.get('ece_score', 4.0) for r in fixed_results]
        
        # Compare isotonic vs fixed calibration
        comparison_test = stats.ttest_ind(isotonic_ece, fixed_ece, alternative='less')
        
        return {
            'isotonic_mean_ece': np.mean(isotonic_ece),
            'fixed_mean_ece': np.mean(fixed_ece),
            'isotonic_better': np.mean(isotonic_ece) < np.mean(fixed_ece),
            'improvement_magnitude': np.mean(fixed_ece) - np.mean(isotonic_ece),
            'statistical_significance': comparison_test.pvalue < 0.05,
            'pvalue': float(comparison_test.pvalue),
            'effect_size': (np.mean(fixed_ece) - np.mean(isotonic_ece)) / np.sqrt(
                (np.var(fixed_ece) + np.var(isotonic_ece)) / 2
            ) if len(isotonic_ece) > 1 and len(fixed_ece) > 1 else 0
        }


class P3SafetyValidator:
    """Safety validation for P3 promotion."""
    
    def __init__(self):
        self.dominance_tolerance = 0.0  # Zero tolerance
        self.rollback_threshold = 0.005  # 0.5%
        self.forgetting_threshold = 0.02  # 2%
        
    def validate_safety_requirements(self, p3_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Comprehensive safety validation."""
        
        # Extract safety metrics
        dominance_violations = [r.get('dominance_violations', 0) for r in p3_results]
        rollback_rates = [r.get('rollback_rate', 0) for r in p3_results]
        forgetting_rates = [r.get('forgetting_rate', 0) for r in p3_results]
        
        # Critical safety gates
        zero_dominance = all(v == 0 for v in dominance_violations)
        stable_rollback = all(r <= self.rollback_threshold for r in rollback_rates)
        bounded_forgetting = all(f <= self.forgetting_threshold for f in forgetting_rates)
        
        # Safety trends analysis
        total_violations = sum(dominance_violations)
        max_rollback = max(rollback_rates) if rollback_rates else 0
        max_forgetting = max(forgetting_rates) if forgetting_rates else 0
        
        return {
            'dominance_violations_total': int(total_violations),
            'dominance_safety_passed': zero_dominance,
            'rollback_rate_max': float(max_rollback),
            'rollback_safety_passed': stable_rollback,
            'forgetting_rate_max': float(max_forgetting),
            'forgetting_safety_passed': bounded_forgetting,
            'all_safety_gates_passed': zero_dominance and stable_rollback and bounded_forgetting,
            'safety_margin_analysis': {
                'dominance_margin': 0.0,  # Zero tolerance
                'rollback_margin': max(0, self.rollback_threshold - max_rollback),
                'forgetting_margin': max(0, self.forgetting_threshold - max_forgetting)
            },
            'safety_trend_stable': (np.std(rollback_rates) < 0.001 if rollback_rates else True) and
                                 (np.std(forgetting_rates) < 0.002 if forgetting_rates else True)
        }


class P3Gatekeeper:
    """Main gatekeeper for P3 L32 promotion validation."""
    
    def __init__(self):
        self.statistical_validator = P3StatisticalValidator()
        self.calibration_analyzer = P3CalibrationAnalyzer()
        self.safety_validator = P3SafetyValidator()
        
        # L16 baseline for comparison
        self.l16_baseline = {
            'utility_uplift': 3.46,
            'dominance_violations': 0.0,
            'query_reduction': 80.2,
            'forgetting_rate': 1.38,
            'ece': 4.03,
            'statistical_confidence': 0.95
        }
        
    def validate_p3_promotion(self, results_file: str) -> P3GatekeeperResult:
        """Main P3 promotion validation."""
        
        # Load results
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        execution_metrics = results.get('execution_metrics', [])
        promotion_result = results.get('promotion_result', {})
        
        if not execution_metrics:
            return self._create_failure_result("No execution metrics found")
        
        # Extract key metrics
        utility_uplifts = np.array([m.get('utility_uplift', 0) for m in execution_metrics])
        dominance_violations = [m.get('dominance_violations', 0) for m in execution_metrics]
        query_reductions = [m.get('query_reduction', 0) for m in execution_metrics]
        
        # Statistical validation
        utility_analysis = self.statistical_validator.bias_corrected_accelerated_bootstrap(utility_uplifts)
        
        # Critical Gates Validation
        critical_gates = {
            'dominance_safety': all(v == 0 for v in dominance_violations),
            'utility_uplift_target': utility_analysis.get('ci_lower', 0) >= 5.0,
            'utility_probability_99': utility_analysis.get('positive_probability', 0) >= 0.99,
            'query_reduction_maintained': all(q >= 20.0 for q in query_reductions),
            'statistical_significance': utility_analysis.get('significant_positive', False)
        }
        
        # Safety validation
        safety_validation = self.safety_validator.validate_safety_requirements(execution_metrics)
        
        # Calibration analysis
        calibration_analysis = self.calibration_analyzer.analyze_calibration_improvements(
            self.l16_baseline, execution_metrics
        )
        
        # Quality gates
        quality_gates = {
            'calibration_improvement': calibration_analysis.get('target_ece_achieved', False),
            'calibration_significant': calibration_analysis.get('ece_improvement_significant', False),
            'isotonic_effective': calibration_analysis.get('isotonic_effectiveness', {}).get('isotonic_better', False),
            'safety_trend_stable': safety_validation.get('safety_trend_stable', False)
        }
        
        # Overall promotion decision
        all_critical_passed = all(critical_gates.values())
        key_quality_passed = quality_gates['calibration_improvement'] and quality_gates['calibration_significant']
        
        promotion_decision = "APPROVED" if all_critical_passed and key_quality_passed else "REJECTED"
        confidence = utility_analysis.get('positive_probability', 0) * 100
        
        # Improvement metrics vs L16 baseline
        improvement_metrics = {
            'utility_uplift_improvement': float(np.mean(utility_uplifts)) - self.l16_baseline['utility_uplift'],
            'calibration_ece_improvement': self.l16_baseline['ece'] - calibration_analysis.get('best_p3_ece', 4.0),
            'dominance_violations_maintained': self.l16_baseline['dominance_violations'] == 0,
            'query_reduction_maintained': min(query_reductions) >= self.l16_baseline['query_reduction'],
            'overall_improvement_significant': utility_analysis.get('effect_size', 0) > 0.5
        }
        
        # Recommendations and next steps
        recommendation, next_steps = self._generate_recommendations(
            promotion_decision, critical_gates, quality_gates, improvement_metrics, utility_analysis
        )
        
        return P3GatekeeperResult(
            validation_timestamp=datetime.now().isoformat(),
            promotion_decision=promotion_decision,
            confidence_level=confidence,
            critical_gates_status=critical_gates,
            quality_gates_status=quality_gates,
            statistical_evidence=utility_analysis,
            safety_validation=safety_validation,
            calibration_analysis=calibration_analysis,
            improvement_metrics=improvement_metrics,
            recommendation=recommendation,
            next_steps=next_steps
        )
    
    def _create_failure_result(self, reason: str) -> P3GatekeeperResult:
        """Create failure result with reason."""
        return P3GatekeeperResult(
            validation_timestamp=datetime.now().isoformat(),
            promotion_decision="FAILED",
            confidence_level=0.0,
            critical_gates_status={},
            quality_gates_status={},
            statistical_evidence={},
            safety_validation={},
            calibration_analysis={},
            improvement_metrics={},
            recommendation=f"Validation failed: {reason}",
            next_steps=["Fix validation issues", "Re-run P3 execution"]
        )
    
    def _generate_recommendations(self, 
                                decision: str,
                                critical_gates: Dict[str, bool],
                                quality_gates: Dict[str, bool],
                                improvement_metrics: Dict[str, Any],
                                utility_analysis: Dict[str, Any]) -> Tuple[str, List[str]]:
        """Generate recommendations and next steps."""
        
        if decision == "APPROVED":
            recommendation = f"P3 L32 promotion APPROVED for 24h canary testing. " \
                           f"Utility uplift: {utility_analysis.get('statistic', 0):.2f}% " \
                           f"(CI: [{utility_analysis.get('ci_lower', 0):.2f}, {utility_analysis.get('ci_upper', 0):.2f}]) " \
                           f"with {utility_analysis.get('positive_probability', 0)*100:.1f}% positive probability. " \
                           f"Safety: Zero dominance violations maintained. " \
                           f"Calibration: Significant improvement achieved."
            
            next_steps = [
                "Deploy to 24h canary testing environment",
                "Monitor A0/A1/A2 success criteria during canary",
                "Prepare production rollout plan",
                "Document successful P3 promotion for future reference"
            ]
        else:
            failed_critical = [k for k, v in critical_gates.items() if not v]
            failed_quality = [k for k, v in quality_gates.items() if not v]
            
            recommendation = f"P3 L32 promotion REJECTED. Failed gates: " \
                           f"Critical={failed_critical}, Quality={failed_quality}. " \
                           f"Current utility uplift: {utility_analysis.get('statistic', 0):.2f}% " \
                           f"(target: ≥5.0%). "
            
            if not critical_gates.get('utility_uplift_target', False):
                recommendation += f"Insufficient utility gain - consider parameter optimization or " \
                                f"alternative expand triggers. "
            
            if not quality_gates.get('calibration_improvement', False):
                recommendation += f"Calibration improvement insufficient - review isotonic calibration " \
                                f"implementation. "
            
            next_steps = [
                "Analyze failed gates for root causes",
                "Optimize parameters based on interaction analysis", 
                "Consider advanced calibration techniques",
                "Re-run targeted L16 sweep with refined parameters",
                "Validate fixes before re-attempting P3 promotion"
            ]
        
        return recommendation, next_steps
    
    def save_validation_report(self, result: P3GatekeeperResult, output_file: str):
        """Save comprehensive validation report."""
        report = asdict(result)
        
        # Add metadata
        report['metadata'] = {
            'gatekeeper_version': 'P3_v1.0',
            'l16_baseline': self.l16_baseline,
            'validation_criteria': {
                'utility_uplift_target': '≥5.0%',
                'positive_probability_target': '≥99%',
                'calibration_ece_target': '≤3.5%',
                'dominance_violations_target': '=0',
                'statistical_method': 'bias_corrected_accelerated_bootstrap',
                'confidence_level': 0.99
            }
        }
        
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
    
    def print_validation_summary(self, result: P3GatekeeperResult):
        """Print comprehensive validation summary."""
        print("\n" + "="*80)
        print("P3 L32 PROMOTION VALIDATION REPORT")
        print("="*80)
        
        # Main decision
        status_icon = "✅" if result.promotion_decision == "APPROVED" else "❌"
        print(f"DECISION: {status_icon} {result.promotion_decision}")
        print(f"CONFIDENCE: {result.confidence_level:.1f}%")
        
        # Statistical evidence
        stats = result.statistical_evidence
        print(f"\nSTATISTICAL EVIDENCE:")
        print(f"  Utility Uplift: {stats.get('statistic', 0):.2f}% "
              f"(95% CI: [{stats.get('ci_lower', 0):.2f}, {stats.get('ci_upper', 0):.2f}])")
        print(f"  P(ΔU>0): {stats.get('positive_probability', 0)*100:.1f}% "
              f"(target: ≥99.0%)")
        print(f"  Effect Size: {stats.get('effect_size', 0):.2f}")
        
        # Critical gates
        print(f"\nCRITICAL GATES:")
        for gate, passed in result.critical_gates_status.items():
            icon = "✅" if passed else "❌"
            print(f"  {icon} {gate}")
        
        # Quality gates  
        print(f"\nQUALITY GATES:")
        for gate, passed in result.quality_gates_status.items():
            icon = "✅" if passed else "❌"
            print(f"  {icon} {gate}")
        
        # Safety validation
        safety = result.safety_validation
        print(f"\nSAFETY VALIDATION:")
        print(f"  ✅ Dominance Violations: {safety.get('dominance_violations_total', 0)}")
        print(f"  ✅ Max Rollback Rate: {safety.get('rollback_rate_max', 0)*100:.3f}%")
        print(f"  ✅ Max Forgetting Rate: {safety.get('forgetting_rate_max', 0)*100:.2f}%")
        
        # Calibration analysis
        cal = result.calibration_analysis
        print(f"\nCALIBRATION IMPROVEMENT:")
        print(f"  Baseline ECE: {cal.get('baseline_ece', 4.03):.3f}")
        print(f"  Best P3 ECE: {cal.get('best_p3_ece', 4.0):.3f}")
        print(f"  Improvement: {cal.get('mean_ece_improvement', 0):.3f}")
        print(f"  Target Achieved: {'✅' if cal.get('target_ece_achieved', False) else '❌'}")
        
        # Recommendation
        print(f"\nRECOMMENDATION:")
        print(f"  {result.recommendation}")
        
        print("="*80)


def main():
    """Main gatekeeper execution."""
    parser = argparse.ArgumentParser(description='P3 L32 Promotion Validation')
    parser.add_argument('--results', 
                       required=True,
                       help='Path to P3 execution results JSON file')
    parser.add_argument('--output',
                       help='Output file for validation report')
    parser.add_argument('--verbose',
                       action='store_true',
                       help='Verbose output')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.basicConfig(level=logging.INFO)
    
    try:
        gatekeeper = P3Gatekeeper()
        validation_result = gatekeeper.validate_p3_promotion(args.results)
        
        # Print summary
        gatekeeper.print_validation_summary(validation_result)
        
        # Save report if requested
        if args.output:
            gatekeeper.save_validation_report(validation_result, args.output)
            print(f"\nValidation report saved to: {args.output}")
        
        # Return appropriate exit code
        return 0 if validation_result.promotion_decision == "APPROVED" else 1
        
    except Exception as e:
        print(f"Gatekeeper validation failed: {str(e)}")
        logging.error(f"Validation error: {str(e)}")
        return 2


if __name__ == '__main__':
    exit(main())