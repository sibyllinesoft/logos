#!/usr/bin/env python3
"""
Gatekeeper Script for LRM V2 Evaluation
Validates evaluation results against acceptance gates defined in TODO.md

Usage:
    python scripts/gatekeeper_v2.py \
      --report artifacts/reports/lrm_v2_eval.json \
      --ci-config ci/gatekeeper.yaml
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple

import yaml

logger = logging.getLogger(__name__)


class GatekeeperV2:
    """Quality gate enforcement for LRM V2 evaluation."""
    
    def __init__(self, config_path: str):
        self.config = self._load_config(config_path)
        self.gates = self.config.get('gates', {})
        self.validation_rules = self.config.get('validation', {})
        self.report_requirements = self.config.get('report_requirements', {})
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load gatekeeper configuration from YAML."""
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_file, 'r') as f:
            return yaml.safe_load(f)
    
    def validate_report(self, report_path: str) -> Tuple[bool, List[str]]:
        """
        Validate evaluation report against all gates.
        
        Args:
            report_path: Path to evaluation JSON report
            
        Returns:
            Tuple of (all_passed, failure_messages)
        """
        # Load report
        report = self._load_report(report_path)
        
        # Track results
        all_passed = True
        failure_messages = []
        
        # Check required files exist
        file_check_passed, file_messages = self._check_required_files()
        if not file_check_passed:
            all_passed = False
            failure_messages.extend(file_messages)
        
        # Check required JSON fields
        field_check_passed, field_messages = self._check_required_fields(report)
        if not field_check_passed:
            all_passed = False
            failure_messages.extend(field_messages)
        
        # Evaluate gates
        gate_results = self._evaluate_gates(report)
        
        for gate_name, (passed, message) in gate_results.items():
            if not passed:
                all_passed = False
                failure_messages.append(f"Gate '{gate_name}': {message}")
            else:
                logger.info(f"✅ Gate '{gate_name}': {message}")
        
        return all_passed, failure_messages
    
    def _load_report(self, report_path: str) -> Dict[str, Any]:
        """Load evaluation report JSON."""
        report_file = Path(report_path)
        if not report_file.exists():
            raise FileNotFoundError(f"Report file not found: {report_path}")
        
        with open(report_file, 'r') as f:
            return json.load(f)
    
    def _check_required_files(self) -> Tuple[bool, List[str]]:
        """Check that all required output files exist."""
        required_files = self.report_requirements.get('required_files', [])
        missing_files = []
        
        for file_path in required_files:
            if not Path(file_path).exists():
                missing_files.append(file_path)
        
        if missing_files:
            messages = [f"Required file missing: {f}" for f in missing_files]
            return False, messages
        
        return True, []
    
    def _check_required_fields(self, report: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Check that report contains all required fields."""
        required_fields = self.report_requirements.get('required_json_fields', [])
        missing_fields = []
        
        for field in required_fields:
            if field not in report:
                missing_fields.append(field)
        
        if missing_fields:
            messages = [f"Required JSON field missing: {f}" for f in missing_fields]
            return False, messages
        
        return True, []
    
    def _evaluate_gates(self, report: Dict[str, Any]) -> Dict[str, Tuple[bool, str]]:
        """Evaluate all gates against the report data."""
        results = {}
        
        for gate_name, gate_config in self.gates.items():
            passed, message = self._evaluate_single_gate(gate_name, gate_config, report)
            results[gate_name] = (passed, message)
        
        return results
    
    def _evaluate_single_gate(self, gate_name: str, gate_config: Dict[str, Any], 
                             report: Dict[str, Any]) -> Tuple[bool, str]:
        """Evaluate a single gate."""
        
        # Handle special case of optional gates
        if not gate_config.get('required', True):
            # Check if we have the data needed to evaluate this gate
            field_name = self._get_report_field_for_gate(gate_name)
            if field_name not in report or report[field_name] is None:
                return True, f"Optional gate - data not available"
        
        # Get the metric value from report
        metric_value = self._extract_metric_value(gate_name, report)
        if metric_value is None:
            return False, f"Metric value not found in report"
        
        # Get expected value and operator
        expected_value = gate_config.get('value')
        operator = gate_config.get('operator', '>=')
        
        # Evaluate condition
        passed = self._evaluate_condition(metric_value, operator, expected_value)
        
        # Create message
        if passed:
            message = f"{metric_value} {operator} {expected_value} ✅"
        else:
            message = f"{metric_value} {operator} {expected_value} ❌"
        
        return passed, message
    
    def _get_report_field_for_gate(self, gate_name: str) -> str:
        """Map gate name to report field name."""
        field_mapping = {
            'success_threshold': 'success_rate',
            'monotone_steps_ratio': 'avg_monotone_steps_ratio', 
            'teacher_match_min': 'avg_teacher_match_ratio',
            'budget_violation': 'budget_violation_rate',
            'dominance_violation': 'dominance_violation_rate'
        }
        return field_mapping.get(gate_name, gate_name)
    
    def _extract_metric_value(self, gate_name: str, report: Dict[str, Any]) -> float:
        """Extract metric value for gate from report."""
        field_name = self._get_report_field_for_gate(gate_name)
        return report.get(field_name)
    
    def _evaluate_condition(self, value: float, operator: str, expected: float) -> bool:
        """Evaluate a condition."""
        if value is None or expected is None:
            return False
        
        try:
            if operator == '>=':
                return value >= expected
            elif operator == '<=':
                return value <= expected
            elif operator == '==':
                return abs(value - expected) < 1e-9
            elif operator == '>':
                return value > expected
            elif operator == '<':
                return value < expected
            else:
                logger.error(f"Unknown operator: {operator}")
                return False
        except (TypeError, ValueError) as e:
            logger.error(f"Error evaluating condition: {e}")
            return False
    
    def generate_detailed_report(self, report_path: str, output_path: str = None) -> str:
        """Generate a detailed gatekeeper report."""
        
        # Validate report
        all_passed, failure_messages = self.validate_report(report_path)
        
        # Load the evaluation report for details
        eval_report = self._load_report(report_path)
        
        # Generate markdown report
        status = "PASS" if all_passed else "FAIL"
        report_lines = [
            f"# Gatekeeper Report - {status}",
            "",
            f"**Evaluation Report:** {report_path}",
            f"**Generated:** {Path().cwd()}",
            "",
            "## Summary",
            "",
            f"- **Overall Status:** {status}",
            f"- **Total Gates:** {len(self.gates)}",
            f"- **Failures:** {len(failure_messages)}",
            "",
        ]
        
        if eval_report:
            report_lines.extend([
                "## Evaluation Metrics",
                "",
                f"- **Success Rate:** {eval_report.get('success_rate', 'N/A'):.3f}",
                f"- **Episodes:** {eval_report.get('episodes', 'N/A')}",
                f"- **Monotone Steps Ratio:** {eval_report.get('avg_monotone_steps_ratio', 'N/A'):.3f}",
                f"- **Budget Violation Rate:** {eval_report.get('budget_violation_rate', 'N/A'):.3f}",
                f"- **Dominance Violation Rate:** {eval_report.get('dominance_violation_rate', 'N/A'):.3f}",
                "",
            ])
        
        # Gate results
        gate_results = self._evaluate_gates(eval_report) if eval_report else {}
        
        report_lines.extend([
            "## Gate Results",
            "",
        ])
        
        for gate_name, gate_config in self.gates.items():
            if gate_name in gate_results:
                passed, message = gate_results[gate_name]
                status_icon = "✅" if passed else "❌"
                status_text = "PASS" if passed else "FAIL"
            else:
                status_icon = "❓"
                status_text = "UNKNOWN"
                message = "Could not evaluate"
            
            report_lines.extend([
                f"### {gate_name}",
                f"**Status:** {status_icon} {status_text}",
                f"**Description:** {gate_config.get('description', 'No description')}",
                f"**Result:** {message}",
                "",
            ])
        
        # Failure details
        if failure_messages:
            report_lines.extend([
                "## Failures",
                "",
            ])
            
            for i, msg in enumerate(failure_messages, 1):
                report_lines.append(f"{i}. {msg}")
            
            report_lines.append("")
        
        # Final verdict
        report_lines.extend([
            f"## Final Verdict: {status}",
            "",
            f"The evaluation {'PASSED' if all_passed else 'FAILED'} the gatekeeper validation.",
        ])
        
        report_content = "\n".join(report_lines)
        
        # Save to file if output path provided
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, 'w') as f:
                f.write(report_content)
            logger.info(f"Detailed report saved to: {output_file}")
        
        return report_content


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Validate LRM V2 evaluation results')
    parser.add_argument('--report', required=True, 
                       help='Path to evaluation JSON report')
    parser.add_argument('--ci-config', required=True,
                       help='Path to gatekeeper YAML config')
    parser.add_argument('--output', 
                       help='Path to save detailed report (optional)')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger.info("Starting gatekeeper validation")
    logger.info(f"Report: {args.report}")
    logger.info(f"Config: {args.ci_config}")
    
    try:
        # Initialize gatekeeper
        gatekeeper = GatekeeperV2(args.ci_config)
        
        # Validate report
        all_passed, failure_messages = gatekeeper.validate_report(args.report)
        
        # Generate detailed report
        if args.output:
            gatekeeper.generate_detailed_report(args.report, args.output)
        
        # Print results
        if all_passed:
            print("✅ GATEKEEPER PASSED")
            print("All acceptance gates have been satisfied.")
            logger.info("All gates passed")
            sys.exit(0)
        else:
            print("❌ GATEKEEPER FAILED")
            print(f"Failed {len(failure_messages)} gate(s):")
            for msg in failure_messages:
                print(f"  - {msg}")
            logger.error("Some gates failed")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Gatekeeper error: {e}")
        print(f"❌ GATEKEEPER ERROR: {e}")
        sys.exit(2)


if __name__ == '__main__':
    main()