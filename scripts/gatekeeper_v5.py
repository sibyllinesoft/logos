#!/usr/bin/env python3
"""
V5 Gatekeeper Script - LRM V5 Unlock Curriculum Gate Enforcement
Validates LRM V5 evaluation results against probe-then-exploit acceptance gates.

Usage:
    python scripts/gatekeeper_v5.py --report artifacts/reports/lrm_v5_eval.json \
      --ci-config ci/gatekeeper_v5.yaml
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple
import yaml

logger = logging.getLogger(__name__)


class V5Gatekeeper:
    """
    V5-specific gatekeeper that validates against V5 unlock curriculum gates:
    
    - Unlock success ≥ 0.90 per template (numeric/symbolic/blocks/combo)  
    - Overall success ≥ 0.74 (V4 floor maintained)
    - Median epistemics per floor ≤ 2.0
    - Queries per puzzle reduced by ≥10% vs V3/V4
    - Probe efficiency ≥ 0.05 ΔRisk/ms
    - Calibration: Brier ≤ 0.12, ECE ≤ 0.03, Coverage ∈ [0.92, 0.98]
    - Invariants: Budget violations = 0, Dominance violations = 0
    """
    
    def __init__(self, ci_config_path: str):
        """Initialize V5 gatekeeper with CI configuration."""
        self.config = self._load_config(ci_config_path)
        logger.info(f"Loaded V5 gatekeeper config from {ci_config_path}")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load CI configuration from YAML."""
        if not Path(config_path).exists():
            logger.warning(f"Config file {config_path} not found, using default gates")
            return self._get_default_config()
        
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default V5 gate configuration with statistical validation."""
        return {
            'version': 'v5',
            'unlock_success_floor_min': 0.90,
            'unlock_lb_wilson_min': 0.90,
            'overall_success_min': 0.74,
            'overall_success_degradation_max': 0.02,
            'median_epistemics_per_floor': 2.0,
            'queries_per_puzzle_delta_min': -0.10,
            'queries_per_puzzle_drop_ci_min': 0.00,
            'probe_efficiency_min': 0.05,
            'reprobe_on_shift_min': 0.85,
            'ablation_drop_min': 0.10,
            'leakage_drop_min': 0.05,
            'brier_max': 0.12,
            'ece_max': 0.03,
            'ci_95_coverage_range': [0.92, 0.98],
            'budget_violation': 0.0,
            'dominance_violation': 0.0,
            'template_gates': {
                'numeric': {'unlock_success_min': 0.90},
                'symbolic': {'unlock_success_min': 0.90},
                'blocks': {'unlock_success_min': 0.90},
                'combo': {'unlock_success_min': 0.90}
            }
        }
    
    def validate_report(self, report_path: str) -> Tuple[bool, List[str]]:
        """
        Validate V5 evaluation report against all acceptance gates.
        
        Args:
            report_path: Path to the JSON evaluation report
            
        Returns:
            Tuple of (all_gates_passed, messages)
        """
        logger.info(f"Validating V5 report: {report_path}")
        
        # Load evaluation report
        report = self._load_report(report_path)
        if not report:
            return False, ["Failed to load V5 evaluation report"]
        
        # Reject demo/deterministic evaluations in production
        if report.get("demo", False) or report.get("deterministic", False):
            return False, ["Production gatekeeper rejects demo/deterministic evaluations. Use stochastic evaluation for promotion."]
        
        # Validate version
        if report.get('variant') != 'V5':
            return False, [f"Expected variant 'V5', got '{report.get('variant')}'"]
        
        # Check if report has pre-computed gate validation
        gate_validation = report.get('gate_validation')
        if gate_validation:
            return self._validate_precomputed_gates(gate_validation)
        
        # Check if this is stochastic report with statistical metrics
        if report.get('stochastic', False):
            return self._validate_stochastic_gates(report)
        
        # Fallback to manual gate validation
        return self._validate_manual_gates(report)
    
    def _validate_precomputed_gates(self, gate_validation: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate using pre-computed gate results from the report."""
        messages = []
        overall_pass = gate_validation.get('overall_pass', False)
        
        logger.info("V5 Gate Validation Results:")
        
        # Check unlock success gates per template
        templates = ['numeric', 'symbolic', 'blocks', 'combo']
        for template in templates:
            gate_key = f'unlock_success_{template}'
            gate_data = gate_validation.get(gate_key)
            
            if gate_data and isinstance(gate_data, dict) and 'pass' in gate_data:
                passed = gate_data['pass']
                threshold = gate_data.get('threshold', 0.90)
                actual = gate_data.get('actual', 0.0)
                
                status = "✅ PASS" if passed else "❌ FAIL"
                msg = f"Unlock {template}: {actual:.3f} >= {threshold}"
                
                logger.info(f"  {status}: {msg}")
                messages.append(f"{status}: {msg}")
        
        # Check other gates
        other_gates = [
            'overall_success_min', 'median_epistemics_per_floor', 'queries_per_puzzle_reduction',
            'probe_efficiency_min', 'brier_max', 'ece_max', 'ci_95_coverage', 
            'budget_violations', 'dominance_violations'
        ]
        
        for gate_name in other_gates:
            gate_data = gate_validation.get(gate_name)
            
            if gate_data and isinstance(gate_data, dict) and 'pass' in gate_data:
                passed = gate_data['pass']
                threshold = gate_data.get('threshold', gate_data.get('range'))
                actual = gate_data.get('actual')
                
                status = "✅ PASS" if passed else "❌ FAIL"
                
                if gate_name == 'ci_95_coverage':
                    msg = f"{gate_name}: {actual:.3f} ∈ [{threshold[0]}, {threshold[1]}]"
                elif gate_name == 'queries_per_puzzle_reduction':
                    msg = f"Query reduction: {actual:.1%} <= {threshold:.1%}"
                else:
                    msg = f"{gate_name}: {actual} vs threshold {threshold}"
                
                logger.info(f"  {status}: {msg}")
                messages.append(f"{status}: {msg}")
        
        if overall_pass:
            messages.append("🎉 All V5 unlock curriculum gates PASSED!")
            messages.append("🏆 Probe-then-exploit strategy successfully demonstrated!")
            return True, messages
        else:
            messages.append("💥 V5 evaluation FAILED unlock curriculum gates!")
            return False, messages
    
    def _validate_stochastic_gates(self, report: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate stochastic V5 report with statistical confidence intervals."""
        messages = []
        all_passed = True
        config = self.config
        
        logger.info("Stochastic V5 Gate Validation Results:")
        
        # Unlock success with Wilson CIs
        unlock_stats = report.get('unlock_success_by_template', {})
        templates = ['numeric', 'symbolic', 'blocks', 'combo']
        
        for template in templates:
            template_stats = unlock_stats.get(template, {})
            success_rate = template_stats.get('success_rate', 0.0)
            wilson_lower = template_stats.get('wilson_ci_lower', 0.0)
            
            # Check point estimate
            point_threshold = config.get('unlock_success_floor_min', 0.90)
            point_pass = success_rate >= point_threshold
            
            # Check Wilson CI lower bound
            wilson_threshold = config.get('unlock_lb_wilson_min', 0.90)
            wilson_pass = wilson_lower >= wilson_threshold
            
            template_pass = point_pass and wilson_pass
            all_passed = all_passed and template_pass
            
            status = "✅ PASS" if template_pass else "❌ FAIL"
            msg = f"Unlock {template}: {success_rate:.3f} (CI: [{wilson_lower:.3f}, {template_stats.get('wilson_ci_upper', 1.0):.3f}]) >= {point_threshold}"
            
            logger.info(f"  {status}: {msg}")
            messages.append(f"{status}: {msg}")
        
        # Overall success
        overall_stats = report.get('overall_success', {})
        overall_rate = overall_stats.get('rate', 0.0)
        overall_threshold = config.get('overall_success_min', 0.74)
        overall_pass = overall_rate >= overall_threshold
        all_passed = all_passed and overall_pass
        
        status = "✅ PASS" if overall_pass else "❌ FAIL"
        msg = f"overall_success_min: {overall_rate:.3f} vs threshold {overall_threshold}"
        logger.info(f"  {status}: {msg}")
        messages.append(f"{status}: {msg}")
        
        # Query reduction with bootstrap CI
        query_stats = report.get('query_reduction_vs_v4', {})
        query_mean = query_stats.get('mean', 0.0)
        query_ci_lower = query_stats.get('bootstrap_ci_lower', 0.0)
        
        query_threshold = config.get('queries_per_puzzle_delta_min', -0.10)
        query_ci_threshold = config.get('queries_per_puzzle_drop_ci_min', 0.00)
        
        query_mean_pass = query_mean <= query_threshold
        query_ci_pass = query_ci_lower >= query_ci_threshold
        query_pass = query_mean_pass and query_ci_pass
        all_passed = all_passed and query_pass
        
        status = "✅ PASS" if query_pass else "❌ FAIL"
        msg = f"Query reduction: {query_mean:.1%} <= {query_threshold:.1%}"
        logger.info(f"  {status}: {msg}")
        messages.append(f"{status}: {msg}")
        
        # Re-probe gate
        reprobe_stats = report.get('reprobe_on_shift', {})
        reprobe_rate = reprobe_stats.get('success_rate', 0.0)
        reprobe_threshold = config.get('reprobe_on_shift_min', 0.85)
        reprobe_pass = reprobe_rate >= reprobe_threshold
        all_passed = all_passed and reprobe_pass
        
        status = "✅ PASS" if reprobe_pass else "❌ FAIL"
        msg = f"Re-probe on shift: {reprobe_rate:.3f} >= {reprobe_threshold}"
        logger.info(f"  {status}: {msg}")
        messages.append(f"{status}: {msg}")
        
        # VOI ablation gate
        voi_stats = report.get('voi_ablation', {})
        voi_drop = voi_stats.get('voi_drop', 0.0)
        voi_threshold = config.get('ablation_drop_min', 0.10)
        voi_pass = voi_drop >= voi_threshold
        all_passed = all_passed and voi_pass
        
        status = "✅ PASS" if voi_pass else "❌ FAIL"
        msg = f"VOI ablation drop: {voi_drop:.3f} >= {voi_threshold}"
        logger.info(f"  {status}: {msg}")
        messages.append(f"{status}: {msg}")
        
        # Leakage guard
        leakage_stats = report.get('leakage_guard', {})
        shuffled_rate = leakage_stats.get('shuffled_success_rate', 0.0)
        leakage_threshold = config.get('leakage_drop_min', 0.05)
        # Leakage drop = (original - shuffled) should be >= threshold
        original_rate = overall_rate
        leakage_drop = original_rate - shuffled_rate
        leakage_pass = leakage_drop >= leakage_threshold
        all_passed = all_passed and leakage_pass
        
        status = "✅ PASS" if leakage_pass else "❌ FAIL"
        msg = f"Leakage guard drop: {leakage_drop:.3f} >= {leakage_threshold}"
        logger.info(f"  {status}: {msg}")
        messages.append(f"{status}: {msg}")
        
        # Traditional calibration gates
        brier = report.get('brier', 0.0)
        brier_threshold = config.get('brier_max', 0.12)
        brier_pass = brier <= brier_threshold
        all_passed = all_passed and brier_pass
        
        status = "✅ PASS" if brier_pass else "❌ FAIL"
        msg = f"brier_max: {brier:.3f} vs threshold {brier_threshold}"
        logger.info(f"  {status}: {msg}")
        messages.append(f"{status}: {msg}")
        
        ece = report.get('ece', 0.0)
        ece_threshold = config.get('ece_max', 0.03)
        ece_pass = ece <= ece_threshold
        all_passed = all_passed and ece_pass
        
        status = "✅ PASS" if ece_pass else "❌ FAIL"
        msg = f"ece_max: {ece:.3f} vs threshold {ece_threshold}"
        logger.info(f"  {status}: {msg}")
        messages.append(f"{status}: {msg}")
        
        ci_coverage = report.get('ci_95_coverage', 0.0)
        coverage_range = config.get('ci_95_coverage_range', [0.92, 0.98])
        coverage_pass = coverage_range[0] <= ci_coverage <= coverage_range[1]
        all_passed = all_passed and coverage_pass
        
        status = "✅ PASS" if coverage_pass else "❌ FAIL"
        msg = f"ci_95_coverage: {ci_coverage:.3f} ∈ {coverage_range}"
        logger.info(f"  {status}: {msg}")
        messages.append(f"{status}: {msg}")
        
        # Invariant gates
        budget_violations = report.get('budget_violation_rate', 0.0)
        budget_threshold = config.get('budget_violation', 0.0)
        budget_pass = budget_violations <= budget_threshold
        all_passed = all_passed and budget_pass
        
        status = "✅ PASS" if budget_pass else "❌ FAIL"
        msg = f"budget_violations: {budget_violations} vs threshold {budget_threshold}"
        logger.info(f"  {status}: {msg}")
        messages.append(f"{status}: {msg}")
        
        dominance_violations = report.get('dominance_violation_rate', 0.0)
        dominance_threshold = config.get('dominance_violation', 0.0)
        dominance_pass = dominance_violations <= dominance_threshold
        all_passed = all_passed and dominance_pass
        
        status = "✅ PASS" if dominance_pass else "❌ FAIL"
        msg = f"dominance_violations: {dominance_violations} vs threshold {dominance_threshold}"
        logger.info(f"  {status}: {msg}")
        messages.append(f"{status}: {msg}")
        
        # Final result
        if all_passed:
            logger.info("✅ V5 GATEKEEPER: ALL STATISTICAL GATES PASSED")
            messages.extend([
                "🎉 All V5 unlock curriculum gates PASSED!",
                "🏆 Probe-then-exploit strategy successfully demonstrated!",
                "📊 Statistical validation confirms production readiness"
            ])
        else:
            logger.info("❌ V5 GATEKEEPER: STATISTICAL GATES FAILED")
            messages.append("💥 V5 stochastic evaluation FAILED statistical gates!")
        
        return all_passed, messages
    
    def _validate_manual_gates(self, report: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Manual gate validation fallback."""
        messages = []
        all_passed = True
        
        config = self.config
        
        # Unlock success per template
        unlock_success_by_template = report.get('unlock_success_by_template', {})
        template_gates = config.get('template_gates', {})
        
        for template, gate_config in template_gates.items():
            unlock_rate = unlock_success_by_template.get(template, 0.0)
            threshold = gate_config.get('unlock_success_min', 0.90)
            passed = unlock_rate >= threshold
            all_passed = all_passed and passed
            
            status = "✅ PASS" if passed else "❌ FAIL"
            messages.append(f"{status}: Unlock {template}: {unlock_rate:.3f} >= {threshold}")
        
        # Overall success gate
        overall_success = report.get('overall_success', 0.0)
        success_threshold = config.get('overall_success_min', 0.74)
        success_pass = overall_success >= success_threshold
        all_passed = all_passed and success_pass
        
        status = "✅ PASS" if success_pass else "❌ FAIL"
        messages.append(f"{status}: Overall success {overall_success:.3f} >= {success_threshold}")
        
        # Median epistemics per floor
        median_epistemics = report.get('median_epistemics_per_floor', 0.0)
        epistemics_threshold = config.get('median_epistemics_per_floor', 2.0)
        epistemics_pass = median_epistemics <= epistemics_threshold
        all_passed = all_passed and epistemics_pass
        
        status = "✅ PASS" if epistemics_pass else "❌ FAIL"
        messages.append(f"{status}: Median epistemics {median_epistemics:.1f} <= {epistemics_threshold}")
        
        # Queries per puzzle reduction
        queries_delta = report.get('queries_per_puzzle_delta_vs_V4', 0.0)
        queries_threshold = config.get('queries_per_puzzle_delta_min', -0.10)
        queries_pass = queries_delta <= queries_threshold
        all_passed = all_passed and queries_pass
        
        status = "✅ PASS" if queries_pass else "❌ FAIL"
        messages.append(f"{status}: Query reduction {queries_delta:.1%} <= {queries_threshold:.1%}")
        
        # Probe efficiency
        probe_efficiency = report.get('probe_efficiency_avg', 0.0)
        probe_threshold = config.get('probe_efficiency_min', 0.05)
        probe_pass = probe_efficiency >= probe_threshold
        all_passed = all_passed and probe_pass
        
        status = "✅ PASS" if probe_pass else "❌ FAIL"
        messages.append(f"{status}: Probe efficiency {probe_efficiency:.4f} >= {probe_threshold}")
        
        # Calibration gates (same as V4)
        brier = report.get('brier', 1.0)
        brier_threshold = config.get('brier_max', 0.12)
        brier_pass = brier <= brier_threshold
        all_passed = all_passed and brier_pass
        
        status = "✅ PASS" if brier_pass else "❌ FAIL"
        messages.append(f"{status}: Brier score {brier:.4f} <= {brier_threshold}")
        
        ece = report.get('ece', 1.0)
        ece_threshold = config.get('ece_max', 0.03)
        ece_pass = ece <= ece_threshold
        all_passed = all_passed and ece_pass
        
        status = "✅ PASS" if ece_pass else "❌ FAIL"
        messages.append(f"{status}: ECE score {ece:.4f} <= {ece_threshold}")
        
        coverage = report.get('ci_95_coverage', 0.0)
        coverage_range = config.get('ci_95_coverage_range', [0.92, 0.98])
        coverage_pass = coverage_range[0] <= coverage <= coverage_range[1]
        all_passed = all_passed and coverage_pass
        
        status = "✅ PASS" if coverage_pass else "❌ FAIL"
        messages.append(f"{status}: CI coverage {coverage:.3f} ∈ [{coverage_range[0]}, {coverage_range[1]}]")
        
        # Invariant gates
        budget_violations = report.get('budget_violation_rate', 1.0)
        budget_pass = budget_violations == 0.0
        all_passed = all_passed and budget_pass
        
        status = "✅ PASS" if budget_pass else "❌ FAIL"
        messages.append(f"{status}: Budget violations {budget_violations}")
        
        dominance_violations = report.get('dominance_violation_rate', 1.0)
        dominance_pass = dominance_violations == 0.0
        all_passed = all_passed and dominance_pass
        
        status = "✅ PASS" if dominance_pass else "❌ FAIL"
        messages.append(f"{status}: Dominance violations {dominance_violations}")
        
        return all_passed, messages
    
    def _load_report(self, report_path: str) -> Dict[str, Any]:
        """Load evaluation report from JSON file."""
        try:
            with open(report_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load V5 report {report_path}: {e}")
            return {}


def main():
    """Main entry point for the V5 gatekeeper."""
    parser = argparse.ArgumentParser(
        description="Validate LRM V5 unlock curriculum results against acceptance gates"
    )
    parser.add_argument(
        '--report', required=True,
        help='Path to V5 evaluation report JSON file'
    )
    parser.add_argument(
        '--ci-config', required=True,
        help='Path to CI gatekeeper V5 configuration YAML'
    )
    parser.add_argument(
        '--verbose', action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger.info(f"🚪 Starting V5 Gatekeeper validation")
    logger.info(f"Report: {args.report}")
    logger.info(f"CI Config: {args.ci_config}")
    
    try:
        # Initialize V5 gatekeeper
        gatekeeper = V5Gatekeeper(args.ci_config)
        
        # Validate report content
        report_valid, messages = gatekeeper.validate_report(args.report)
        
        # Print results
        if report_valid:
            logger.info("✅ V5 GATEKEEPER: ALL GATES PASSED")
            for message in messages:
                logger.info(message)
            print("\n🎉 LRM V5 unlock curriculum meets all acceptance criteria!")
            print("🏆 Probe-then-exploit strategy successfully demonstrated!")
            print("✅ Ready for production deployment")
            sys.exit(0)
        else:
            logger.error("❌ V5 GATEKEEPER: GATE FAILURES DETECTED")
            for message in messages:
                logger.error(message)
            print("\n💥 LRM V5 evaluation FAILED unlock curriculum gates!")
            print("❌ Probe-then-exploit strategy needs improvement")
            print("❌ Not ready for production deployment")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"V5 Gatekeeper execution failed: {e}")
        print(f"🚨 V5 Gatekeeper error: {e}")
        sys.exit(2)


if __name__ == '__main__':
    main()