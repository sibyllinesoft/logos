#!/usr/bin/env python3
"""
R4 - Enhanced Gatekeeper with Ablation Studies
===============================================

Enhanced production gatekeeper with comprehensive ablation framework:
- Wilson-LB ≥0.90 per template  
- Golden τ ≥0.5 correlation with true VOI
- ≥90% unlock per template
- Ablation studies: no entropy bonus, no variance penalty, DR → IPS only, listwise → pairwise

Key Features:
- Statistical validation with Wilson confidence intervals
- Comprehensive ablation framework
- Production readiness gates
- Robustness testing across seeds

Usage:
    python scripts/gatekeeper_enhanced.py --report artifacts/reports/enhanced_eval.json --config ci/gatekeeper_enhanced.yaml
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import yaml
import numpy as np
from scipy import stats
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class AblationResult:
    """Result of a single ablation study."""
    ablation_name: str
    baseline_metric: float
    ablated_metric: float
    delta: float  # baseline - ablated (positive = ablation hurts)
    relative_delta: float  # delta / baseline
    significant: bool
    p_value: float


@dataclass
class RobustnessResult:
    """Result of robustness testing across seeds."""
    metric_name: str
    values_across_seeds: List[float]
    mean_value: float
    std_dev: float
    coefficient_of_variation: float
    min_value: float
    max_value: float
    seed_drift: float  # max - min


class EnhancedGatekeeper:
    """
    Enhanced gatekeeper for R4 validation with comprehensive ablation studies.
    
    Validates against:
    - Statistical gates: Wilson-LB ≥0.90 per template
    - Correlation gates: τ ≥0.5 with true VOI  
    - Performance gates: ≥90% unlock per template
    - Robustness gates: seed drift ≤2% abs unlock
    """
    
    def __init__(self, config_path: str):
        self.config = self._load_config(config_path)
        logger.info(f"Enhanced gatekeeper loaded from {config_path}")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load enhanced gatekeeper configuration."""
        if not Path(config_path).exists():
            logger.warning(f"Config {config_path} not found, using enhanced defaults")
            return self._get_enhanced_default_config()
        
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _get_enhanced_default_config(self) -> Dict[str, Any]:
        """Enhanced default configuration with R4 gates."""
        return {
            'version': 'enhanced_r4',
            # Statistical gates
            'wilson_lb_min': 0.90,
            'confidence_level': 0.95,
            'min_samples_per_template': 30,
            
            # Performance gates  
            'unlock_success_min': 0.90,
            'probe_efficiency_min': 0.05,
            'overall_success_min': 0.74,
            
            # Correlation gates
            'tau_kendall_min': 0.5,
            'tau_significance_level': 0.05,
            
            # Calibration gates
            'brier_max': 0.12,
            'ece_max': 0.03,
            'ci_95_coverage_range': [0.92, 0.98],
            
            # Robustness gates
            'max_seed_drift': 0.02,  # 2% absolute
            'min_seeds': 3,
            'cv_threshold': 0.1,  # Coefficient of variation
            
            # Ablation gates
            'ablation_thresholds': {
                'no_entropy_bonus': 0.10,  # Min degradation to prove entropy bonus value
                'no_variance_penalty': 0.05,  # Min improvement to prove variance penalty value
                'ips_vs_dr': 0.05,  # Min improvement for DR over IPS
                'listwise_vs_pairwise': 0.03  # Min improvement for listwise over pairwise
            },
            
            # Template specifications
            'templates': ['numeric', 'symbolic', 'blocks', 'combo'],
            
            # Invariant gates (zero tolerance)
            'budget_violation_max': 0.0,
            'dominance_violation_max': 0.0
        }
    
    def validate_enhanced_report(self, report_path: str) -> Tuple[bool, List[str]]:
        """
        Validate enhanced evaluation report against R4 acceptance gates.
        
        Returns:
            Tuple of (all_gates_passed, detailed_messages)
        """
        logger.info(f"🚪 Enhanced gatekeeper validating: {report_path}")
        
        # Load evaluation report
        report = self._load_report(report_path)
        if not report:
            return False, ["Failed to load enhanced evaluation report"]
        
        # Validate report structure
        if not self._validate_report_structure(report):
            return False, ["Enhanced report missing required structure"]
        
        messages = []
        all_gates_passed = True
        
        # Gate 1: Statistical validation (Wilson confidence intervals)
        wilson_passed, wilson_messages = self._validate_wilson_gates(report)
        messages.extend(wilson_messages)
        all_gates_passed = all_gates_passed and wilson_passed
        
        # Gate 2: Performance validation
        perf_passed, perf_messages = self._validate_performance_gates(report)
        messages.extend(perf_messages)
        all_gates_passed = all_gates_passed and perf_passed
        
        # Gate 3: Correlation validation (golden τ)
        corr_passed, corr_messages = self._validate_correlation_gates(report)
        messages.extend(corr_messages)
        all_gates_passed = all_gates_passed and corr_passed
        
        # Gate 4: Calibration validation
        cal_passed, cal_messages = self._validate_calibration_gates(report)
        messages.extend(cal_messages)
        all_gates_passed = all_gates_passed and cal_passed
        
        # Gate 5: Robustness validation
        robust_passed, robust_messages = self._validate_robustness_gates(report)
        messages.extend(robust_messages)
        all_gates_passed = all_gates_passed and robust_passed
        
        # Gate 6: Ablation validation
        ablation_passed, ablation_messages = self._validate_ablation_gates(report)
        messages.extend(ablation_messages)
        all_gates_passed = all_gates_passed and ablation_passed
        
        # Gate 7: Invariant validation
        invariant_passed, invariant_messages = self._validate_invariant_gates(report)
        messages.extend(invariant_messages)
        all_gates_passed = all_gates_passed and invariant_passed
        
        return all_gates_passed, messages
    
    def _validate_report_structure(self, report: Dict[str, Any]) -> bool:
        """Validate that report has required enhanced structure."""
        required_sections = [
            'statistical_validation',
            'performance_metrics',
            'correlation_analysis', 
            'ablation_studies',
            'robustness_testing'
        ]
        
        missing_sections = [section for section in required_sections if section not in report]
        if missing_sections:
            logger.error(f"Enhanced report missing sections: {missing_sections}")
            return False
        
        return True
    
    def _validate_wilson_gates(self, report: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate Wilson confidence interval gates."""
        messages = []
        all_passed = True
        
        statistical_data = report.get('statistical_validation', {})
        wilson_data = statistical_data.get('wilson_confidence_intervals', {})
        
        logger.info("🔬 Statistical Gates (Wilson CI):")
        
        for template in self.config['templates']:
            template_wilson = wilson_data.get(template, {})
            
            # Extract Wilson CI bounds
            lower_bound = template_wilson.get('lower_bound', 0.0)
            point_estimate = template_wilson.get('point_estimate', 0.0)
            n_samples = template_wilson.get('n_samples', 0)
            
            # Check sample size
            min_samples = self.config['min_samples_per_template']
            if n_samples < min_samples:
                all_passed = False
                message = f"❌ {template}: Insufficient samples {n_samples} < {min_samples}"
                messages.append(message)
                logger.info(f"  {message}")
                continue
            
            # Check Wilson lower bound
            wilson_threshold = self.config['wilson_lb_min']
            wilson_passed = lower_bound >= wilson_threshold
            
            if not wilson_passed:
                all_passed = False
            
            status = "✅ PASS" if wilson_passed else "❌ FAIL"
            message = f"{status} {template}: Wilson-LB {lower_bound:.3f} >= {wilson_threshold} (n={n_samples})"
            messages.append(message)
            logger.info(f"  {message}")
        
        return all_passed, messages
    
    def _validate_performance_gates(self, report: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate performance gates."""
        messages = []
        all_passed = True
        
        perf_data = report.get('performance_metrics', {})
        
        logger.info("⚡ Performance Gates:")
        
        # Template unlock success rates
        template_success = perf_data.get('unlock_success_by_template', {})
        unlock_threshold = self.config['unlock_success_min']
        
        for template in self.config['templates']:
            unlock_rate = template_success.get(template, 0.0)
            unlock_passed = unlock_rate >= unlock_threshold
            
            if not unlock_passed:
                all_passed = False
            
            status = "✅ PASS" if unlock_passed else "❌ FAIL"
            message = f"{status} {template}: Unlock {unlock_rate:.3f} >= {unlock_threshold}"
            messages.append(message)
            logger.info(f"  {message}")
        
        # Overall success rate
        overall_success = perf_data.get('overall_success_rate', 0.0)
        overall_threshold = self.config['overall_success_min']
        overall_passed = overall_success >= overall_threshold
        
        if not overall_passed:
            all_passed = False
        
        status = "✅ PASS" if overall_passed else "❌ FAIL"
        message = f"{status} Overall: {overall_success:.3f} >= {overall_threshold}"
        messages.append(message)
        logger.info(f"  {message}")
        
        # Probe efficiency
        probe_efficiency = perf_data.get('probe_efficiency_avg', 0.0)
        probe_threshold = self.config['probe_efficiency_min']
        probe_passed = probe_efficiency >= probe_threshold
        
        if not probe_passed:
            all_passed = False
        
        status = "✅ PASS" if probe_passed else "❌ FAIL"
        message = f"{status} Probe efficiency: {probe_efficiency:.4f} >= {probe_threshold}"
        messages.append(message)
        logger.info(f"  {message}")
        
        return all_passed, messages
    
    def _validate_correlation_gates(self, report: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate correlation gates (golden τ)."""
        messages = []
        all_passed = True
        
        corr_data = report.get('correlation_analysis', {})
        
        logger.info("🎯 Correlation Gates (Golden τ):")
        
        for template in self.config['templates']:
            template_corr = corr_data.get(template, {})
            
            tau_kendall = template_corr.get('tau_kendall', 0.0)
            tau_p_value = template_corr.get('tau_p_value', 1.0)
            
            # Check correlation strength
            tau_threshold = self.config['tau_kendall_min']
            tau_strength_passed = tau_kendall >= tau_threshold
            
            # Check statistical significance
            significance_level = self.config['tau_significance_level']
            tau_sig_passed = tau_p_value <= significance_level
            
            tau_passed = tau_strength_passed and tau_sig_passed
            
            if not tau_passed:
                all_passed = False
            
            status = "✅ PASS" if tau_passed else "❌ FAIL"
            message = f"{status} {template}: τ={tau_kendall:.3f} >= {tau_threshold} (p={tau_p_value:.4f})"
            messages.append(message)
            logger.info(f"  {message}")
        
        return all_passed, messages
    
    def _validate_calibration_gates(self, report: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate calibration gates."""
        messages = []
        all_passed = True
        
        cal_data = report.get('calibration_metrics', {})
        
        logger.info("📊 Calibration Gates:")
        
        # Brier score
        brier_score = cal_data.get('brier_score', 1.0)
        brier_threshold = self.config['brier_max']
        brier_passed = brier_score <= brier_threshold
        
        if not brier_passed:
            all_passed = False
        
        status = "✅ PASS" if brier_passed else "❌ FAIL"
        message = f"{status} Brier: {brier_score:.4f} <= {brier_threshold}"
        messages.append(message)
        logger.info(f"  {message}")
        
        # Expected Calibration Error
        ece = cal_data.get('expected_calibration_error', 1.0)
        ece_threshold = self.config['ece_max']
        ece_passed = ece <= ece_threshold
        
        if not ece_passed:
            all_passed = False
        
        status = "✅ PASS" if ece_passed else "❌ FAIL"
        message = f"{status} ECE: {ece:.4f} <= {ece_threshold}"
        messages.append(message)
        logger.info(f"  {message}")
        
        # CI Coverage
        ci_coverage = cal_data.get('ci_95_coverage', 0.0)
        coverage_range = self.config['ci_95_coverage_range']
        coverage_passed = coverage_range[0] <= ci_coverage <= coverage_range[1]
        
        if not coverage_passed:
            all_passed = False
        
        status = "✅ PASS" if coverage_passed else "❌ FAIL"
        message = f"{status} CI Coverage: {ci_coverage:.3f} ∈ [{coverage_range[0]}, {coverage_range[1]}]"
        messages.append(message)
        logger.info(f"  {message}")
        
        return all_passed, messages
    
    def _validate_robustness_gates(self, report: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate robustness across seeds."""
        messages = []
        all_passed = True
        
        robust_data = report.get('robustness_testing', {})
        
        logger.info("🔒 Robustness Gates:")
        
        # Check minimum seeds
        n_seeds = robust_data.get('n_seeds', 0)
        min_seeds = self.config['min_seeds']
        
        if n_seeds < min_seeds:
            all_passed = False
            message = f"❌ Insufficient seeds: {n_seeds} < {min_seeds}"
            messages.append(message)
            logger.info(f"  {message}")
            return all_passed, messages
        
        # Template-wise seed drift
        template_robustness = robust_data.get('template_robustness', {})
        max_drift_threshold = self.config['max_seed_drift']
        
        for template in self.config['templates']:
            template_robust = template_robustness.get(template, {})
            
            seed_drift = template_robust.get('seed_drift', 1.0)
            cv = template_robust.get('coefficient_of_variation', 1.0)
            
            # Check seed drift
            drift_passed = seed_drift <= max_drift_threshold
            
            # Check coefficient of variation
            cv_threshold = self.config['cv_threshold']
            cv_passed = cv <= cv_threshold
            
            template_robust_passed = drift_passed and cv_passed
            
            if not template_robust_passed:
                all_passed = False
            
            status = "✅ PASS" if template_robust_passed else "❌ FAIL"
            message = f"{status} {template}: drift={seed_drift:.3f} <= {max_drift_threshold}, CV={cv:.3f} <= {cv_threshold}"
            messages.append(message)
            logger.info(f"  {message}")
        
        return all_passed, messages
    
    def _validate_ablation_gates(self, report: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate ablation study results."""
        messages = []
        all_passed = True
        
        ablation_data = report.get('ablation_studies', {})
        ablation_thresholds = self.config['ablation_thresholds']
        
        logger.info("🔬 Ablation Gates:")
        
        # Define expected ablations
        expected_ablations = [
            'no_entropy_bonus',
            'no_variance_penalty',
            'ips_vs_dr',
            'listwise_vs_pairwise'
        ]
        
        for ablation_name in expected_ablations:
            ablation_result = ablation_data.get(ablation_name, {})
            
            if not ablation_result:
                all_passed = False
                message = f"❌ Missing ablation: {ablation_name}"
                messages.append(message)
                logger.info(f"  {message}")
                continue
            
            delta = ablation_result.get('delta', 0.0)
            significant = ablation_result.get('significant', False)
            threshold = ablation_thresholds.get(ablation_name, 0.05)
            
            # Check ablation effect size and significance
            if ablation_name in ['no_entropy_bonus', 'ips_vs_dr', 'listwise_vs_pairwise']:
                # For these, we expect baseline > ablated (positive delta)
                ablation_passed = delta >= threshold and significant
                comparison = ">="
            else:  # no_variance_penalty
                # For variance penalty, we expect ablation might be better (negative delta OK)
                ablation_passed = abs(delta) >= threshold and significant
                comparison = "abs >= "
            
            if not ablation_passed:
                all_passed = False
            
            status = "✅ PASS" if ablation_passed else "❌ FAIL"
            message = f"{status} {ablation_name}: Δ={delta:.3f} {comparison} {threshold} (sig={significant})"
            messages.append(message)
            logger.info(f"  {message}")
        
        return all_passed, messages
    
    def _validate_invariant_gates(self, report: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate invariant gates (zero tolerance)."""
        messages = []
        all_passed = True
        
        invariant_data = report.get('invariant_validation', {})
        
        logger.info("⚖️  Invariant Gates:")
        
        # Budget violations
        budget_violations = invariant_data.get('budget_violation_rate', 1.0)
        budget_threshold = self.config['budget_violation_max']
        budget_passed = budget_violations <= budget_threshold
        
        if not budget_passed:
            all_passed = False
        
        status = "✅ PASS" if budget_passed else "❌ FAIL"
        message = f"{status} Budget violations: {budget_violations:.4f} <= {budget_threshold}"
        messages.append(message)
        logger.info(f"  {message}")
        
        # Dominance violations  
        dominance_violations = invariant_data.get('dominance_violation_rate', 1.0)
        dominance_threshold = self.config['dominance_violation_max']
        dominance_passed = dominance_violations <= dominance_threshold
        
        if not dominance_passed:
            all_passed = False
        
        status = "✅ PASS" if dominance_passed else "❌ FAIL"
        message = f"{status} Dominance violations: {dominance_violations:.4f} <= {dominance_threshold}"
        messages.append(message)
        logger.info(f"  {message}")
        
        return all_passed, messages
    
    def _load_report(self, report_path: str) -> Dict[str, Any]:
        """Load enhanced evaluation report."""
        try:
            with open(report_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load enhanced report {report_path}: {e}")
            return {}


def main():
    """Main entry point for enhanced gatekeeper."""
    parser = argparse.ArgumentParser(description="Enhanced gatekeeper with ablation validation")
    parser.add_argument('--report', required=True, help='Enhanced evaluation report JSON file')
    parser.add_argument('--config', required=True, help='Enhanced gatekeeper configuration YAML')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger.info("🚪 Starting Enhanced Gatekeeper (R4)")
    logger.info(f"Report: {args.report}")
    logger.info(f"Config: {args.config}")
    
    try:
        # Initialize enhanced gatekeeper
        gatekeeper = EnhancedGatekeeper(args.config)
        
        # Validate enhanced report
        all_passed, messages = gatekeeper.validate_enhanced_report(args.report)
        
        # Print results
        if all_passed:
            logger.info("✅ ENHANCED GATEKEEPER: ALL GATES PASSED")
            for message in messages:
                logger.info(message)
            print("\n🎉 Enhanced epistemic learning system meets all R4 acceptance criteria!")
            print("🏆 Doubly-robust supervision with lookahead scheduling successfully validated!")
            print("🔬 Comprehensive ablation studies confirm component contributions!")
            print("🔒 Robustness testing validates production readiness!")
            print("✅ Ready for deployment")
            sys.exit(0)
        else:
            logger.error("❌ ENHANCED GATEKEEPER: GATE FAILURES DETECTED")
            for message in messages:
                logger.error(message)
            print("\n💥 Enhanced epistemic learning system FAILED R4 gates!")
            print("❌ System requires further development")
            print("❌ Not ready for production deployment")
            sys.exit(1)
    
    except Exception as e:
        logger.error(f"Enhanced gatekeeper execution failed: {e}")
        print(f"🚨 Enhanced gatekeeper error: {e}")
        sys.exit(2)


if __name__ == '__main__':
    main()