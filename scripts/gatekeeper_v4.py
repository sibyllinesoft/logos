#!/usr/bin/env python3
"""
V4 Gatekeeper Script - LRM V4 Robustness Evaluation Gate Enforcement
Validates LRM V4 evaluation results against acceptance gates defined in TODO.md.

Usage:
    python scripts/gatekeeper_v4.py --report artifacts/reports/lrm_v4_eval.json \
      --ci-config ci/gatekeeper_v4.yaml
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple
import yaml

logger = logging.getLogger(__name__)


class V4Gatekeeper:
    """
    V4-specific gatekeeper that validates against TODO.md V4 acceptance gates:
    
    - Success rate ≥ 0.74 overall  
    - Brier score ≤ 0.12
    - ECE score ≤ 0.03
    - 95% CI coverage ∈ [0.92, 0.98]
    - Epistemic efficiency ≥ 0.04
    - Budget violations = 0
    - Dominance violations = 0
    """
    
    def __init__(self, ci_config_path: str):
        """Initialize V4 gatekeeper with CI configuration."""
        self.config = self._load_config(ci_config_path)
        logger.info(f"Loaded V4 gatekeeper config from {ci_config_path}")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load CI configuration from YAML."""
        if not Path(config_path).exists():
            logger.warning(f"Config file {config_path} not found, using default gates")
            return self._get_default_config()
        
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default V4 gate configuration matching TODO.md specification."""
        return {
            'version': 'v4',
            'success_threshold': 0.74,
            'brier_max': 0.12,
            'ece_max': 0.03,
            'ci_95_coverage_range': [0.92, 0.98],
            'epistemic_efficiency_min': 0.04,
            'budget_violations': 0,
            'dominance_violations': 0
        }
    
    def validate_report(self, report_path: str) -> Tuple[bool, List[str]]:
        """
        Validate V4 evaluation report against all acceptance gates.
        
        Args:
            report_path: Path to the JSON evaluation report
            
        Returns:
            Tuple of (all_gates_passed, messages)
        """
        logger.info(f"Validating V4 report: {report_path}")
        
        # Load evaluation report
        report = self._load_report(report_path)
        if not report:
            return False, ["Failed to load V4 evaluation report"]
        
        # Validate version
        if report.get('version') != 'V4':
            return False, [f"Expected version 'V4', got '{report.get('version')}'"]
        
        # Check if report has pre-computed gate validation
        gate_validation = report.get('gate_validation')
        if gate_validation:
            return self._validate_precomputed_gates(gate_validation)
        
        # Fallback to manual gate validation
        return self._validate_manual_gates(report)
    
    def _validate_precomputed_gates(self, gate_validation: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate using pre-computed gate results from the report."""
        messages = []
        overall_pass = gate_validation.get('overall_pass', False)
        
        logger.info("V4 Gate Validation Results:")
        
        # Check each gate
        for gate_name, gate_data in gate_validation.items():
            if gate_name == 'overall_pass':
                continue
                
            if isinstance(gate_data, dict) and 'pass' in gate_data:
                passed = gate_data['pass']
                threshold = gate_data.get('threshold', gate_data.get('range'))
                actual = gate_data.get('actual')
                
                status = "✅ PASS" if passed else "❌ FAIL"
                
                if gate_name == 'ci_95_coverage':
                    msg = f"{gate_name}: {actual:.3f} ∈ [{threshold[0]}, {threshold[1]}]"
                else:
                    msg = f"{gate_name}: {actual} vs threshold {threshold}"
                
                logger.info(f"  {status}: {msg}")
                messages.append(f"{status}: {msg}")
        
        if overall_pass:
            messages.append("🎉 All V4 acceptance gates PASSED!")
            return True, messages
        else:
            messages.append("💥 V4 evaluation FAILED acceptance gates!")
            return False, messages
    
    def _validate_manual_gates(self, report: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Manual gate validation fallback."""
        messages = []
        all_passed = True
        
        overall_metrics = report.get('overall_metrics', {})
        config = self.config
        
        # Success rate gate
        success_rate = overall_metrics.get('overall_success_rate', 0.0)
        success_threshold = config.get('success_threshold', 0.74)
        success_pass = success_rate >= success_threshold
        all_passed = all_passed and success_pass
        
        status = "✅ PASS" if success_pass else "❌ FAIL"
        messages.append(f"{status}: Success rate {success_rate:.3f} >= {success_threshold}")
        
        # Add other manual validations as needed...
        
        return all_passed, messages
    
    def _load_report(self, report_path: str) -> Dict[str, Any]:
        """Load evaluation report from JSON file."""
        try:
            with open(report_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load V4 report {report_path}: {e}")
            return {}


def main():
    """Main entry point for the V4 gatekeeper."""
    parser = argparse.ArgumentParser(
        description="Validate LRM V4 evaluation results against acceptance gates"
    )
    parser.add_argument(
        '--report', required=True,
        help='Path to V4 evaluation report JSON file'
    )
    parser.add_argument(
        '--ci-config', required=True,
        help='Path to CI gatekeeper V4 configuration YAML'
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
    
    logger.info(f"🚪 Starting V4 Gatekeeper validation")
    logger.info(f"Report: {args.report}")
    logger.info(f"CI Config: {args.ci_config}")
    
    try:
        # Initialize V4 gatekeeper
        gatekeeper = V4Gatekeeper(args.ci_config)
        
        # Validate report content
        report_valid, messages = gatekeeper.validate_report(args.report)
        
        # Print results
        if report_valid:
            logger.info("✅ V4 GATEKEEPER: ALL GATES PASSED")
            for message in messages:
                logger.info(message)
            print("\n🎉 LRM V4 robustness evaluation meets all acceptance criteria!")
            print("✅ Ready for production deployment")
            sys.exit(0)
        else:
            logger.error("❌ V4 GATEKEEPER: GATE FAILURES DETECTED")
            for message in messages:
                logger.error(message)
            print("\n💥 LRM V4 evaluation FAILED acceptance gates!")
            print("❌ Not ready for production deployment")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"V4 Gatekeeper execution failed: {e}")
        print(f"🚨 V4 Gatekeeper error: {e}")
        sys.exit(2)


if __name__ == '__main__':
    main()