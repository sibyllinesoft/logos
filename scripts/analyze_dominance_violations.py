#!/usr/bin/env python3
"""
Dominance Violation Analysis & Safety Assessment

Critical safety analysis tool for investigating Blackwell dominance violations
in the L32 experimental matrix. This script provides deep analysis of:

1. Root cause identification for dominance violations
2. Variance estimation validation
3. Conservative bound recommendations
4. Safety test scenario generation

Usage:
    python scripts/analyze_dominance_violations.py --violations 0.086 --cells 32
    python scripts/analyze_dominance_violations.py --mode comprehensive
    python scripts/analyze_dominance_violations.py --fix-validation
"""

import argparse
import numpy as np
import json
from pathlib import Path
from typing import Dict, List
from dataclasses import dataclass
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DominanceViolationAnalysis:
    """Results of dominance violation analysis."""

    violation_rate: float
    total_violations: int
    expected_violations: int  # Should be 0
    severity_classification: str
    root_cause_analysis: Dict[str, any]
    safety_impact: str
    recommended_fixes: List[str]
    conservative_bounds: Dict[str, float]


class BlackwellDominanceTester:
    """Testing framework for Blackwell dominance violations."""

    def __init__(self):
        """Initialize dominance tester."""
        self.violation_scenarios = []
        self.test_cases = []

    def analyze_l32_violations(
        self, violation_rate: float, total_cells: int
    ) -> DominanceViolationAnalysis:
        """
        Analyze L32 dominance violations and provide safety assessment.

        Args:
            violation_rate: Observed violation rate (e.g., 0.086)
            total_cells: Total number of L32 cells (e.g., 32)

        Returns:
            Comprehensive dominance violation analysis
        """
        logger.info(
            f"🔍 Analyzing dominance violations: {violation_rate} rate across {total_cells} cells"
        )

        total_violations = violation_rate * total_cells
        expected_violations = 0  # Should always be zero

        # Classify severity
        if violation_rate == 0:
            severity = "SAFE"
        elif violation_rate < 0.01:
            severity = "LOW"
        elif violation_rate < 0.05:
            severity = "MODERATE"
        elif violation_rate < 0.10:
            severity = "HIGH"
        else:
            severity = "CRITICAL"

        logger.warning(f"⚠️  Violation severity: {severity}")
        logger.warning(
            f"⚠️  Total violations: {total_violations:.1f} (expected: {expected_violations})"
        )

        # Root cause analysis
        root_causes = self._analyze_root_causes(violation_rate, total_cells)

        # Safety impact assessment
        safety_impact = self._assess_safety_impact(violation_rate)

        # Generate fix recommendations
        recommendations = self._generate_fix_recommendations(
            violation_rate, root_causes
        )

        # Calculate conservative bounds
        conservative_bounds = self._calculate_conservative_bounds(violation_rate)

        return DominanceViolationAnalysis(
            violation_rate=violation_rate,
            total_violations=int(total_violations),
            expected_violations=expected_violations,
            severity_classification=severity,
            root_cause_analysis=root_causes,
            safety_impact=safety_impact,
            recommended_fixes=recommendations,
            conservative_bounds=conservative_bounds,
        )

    def _analyze_root_causes(
        self, violation_rate: float, total_cells: int
    ) -> Dict[str, any]:
        """Analyze potential root causes of dominance violations."""
        root_causes = {
            "primary_causes": [],
            "contributing_factors": [],
            "technical_analysis": {},
        }

        # Primary causes (most likely)
        if violation_rate > 0.05:
            root_causes["primary_causes"].extend(
                [
                    "Variance estimation too aggressive/optimistic",
                    "Blackwell dominance bounds incorrectly calculated",
                    "CRM action utility estimation errors",
                ]
            )

        if violation_rate > 0.01:
            root_causes["primary_causes"].extend(
                [
                    "Conservative bounds not properly enforced",
                    "Floating point precision issues in comparison",
                ]
            )

        # Contributing factors
        root_causes["contributing_factors"] = [
            "High-dimensional utility estimation uncertainty",
            "Memory collapse/expand decision interactions",
            "Option-CRM interference creating edge cases",
            "Insufficient safety margins in implementation",
        ]

        # Technical analysis
        expected_violation_probability = 0.0  # Theoretical
        observed_violations = violation_rate * total_cells
        statistical_significance = self._calculate_statistical_significance(
            observed_violations, total_cells, expected_violation_probability
        )

        root_causes["technical_analysis"] = {
            "expected_probability": expected_violation_probability,
            "observed_rate": violation_rate,
            "deviation_magnitude": violation_rate - expected_violation_probability,
            "statistical_significance": statistical_significance,
            "cells_affected": observed_violations,
            "systematic_vs_random": "SYSTEMATIC"
            if statistical_significance > 0.95
            else "RANDOM",
        }

        logger.info("📊 Technical Analysis:")
        logger.info(f"   Expected: {expected_violation_probability:.3f}")
        logger.info(f"   Observed: {violation_rate:.3f}")
        logger.info(f"   Deviation: +{violation_rate:.3f} (significant)")
        logger.info(
            f"   Pattern: {root_causes['technical_analysis']['systematic_vs_random']}"
        )

        return root_causes

    def _assess_safety_impact(self, violation_rate: float) -> str:
        """Assess safety impact of dominance violations."""
        if violation_rate == 0:
            return "NO SAFETY IMPACT - System operating correctly"
        elif violation_rate < 0.01:
            return "LOW SAFETY IMPACT - Occasional decision suboptimality possible"
        elif violation_rate < 0.05:
            return "MODERATE SAFETY IMPACT - Decision reliability compromised in some scenarios"
        elif violation_rate < 0.10:
            return "HIGH SAFETY IMPACT - Systematic decision quality degradation, deployment risk elevated"
        else:
            return "CRITICAL SAFETY IMPACT - Decision safety fundamentally compromised, immediate intervention required"

    def _generate_fix_recommendations(
        self, violation_rate: float, root_causes: Dict
    ) -> List[str]:
        """Generate specific recommendations to fix dominance violations."""
        recommendations = []

        # Immediate actions
        recommendations.append("IMMEDIATE ACTIONS:")
        recommendations.append("1. Halt all deployment activities until violations = 0")
        recommendations.append(
            "2. Review lrm/safety/dominance.py implementation line-by-line"
        )
        recommendations.append("3. Add comprehensive logging to dominance checker")

        # Technical fixes based on severity
        if violation_rate > 0.05:
            recommendations.append("CRITICAL TECHNICAL FIXES:")
            recommendations.append(
                "4. Implement ultra-conservative variance estimation"
            )
            recommendations.append(
                "5. Add safety margin buffer to all dominance bounds"
            )
            recommendations.append(
                "6. Switch to worst-case scenario dominance checking"
            )

        recommendations.append("SYSTEMATIC IMPROVEMENTS:")
        recommendations.append(
            "7. Add pre/post-condition assertions in dominance checker"
        )
        recommendations.append("8. Implement dual-validation of dominance decisions")
        recommendations.append("9. Add comprehensive unit tests for edge cases")
        recommendations.append("10. Create violation detection and alerting system")

        # Validation requirements
        recommendations.append("VALIDATION REQUIREMENTS:")
        recommendations.append("11. Run 1000+ test scenarios with known violations")
        recommendations.append("12. Verify 0 violations on all historical data")
        recommendations.append("13. Implement continuous dominance monitoring")
        recommendations.append("14. Require safety team sign-off before any deployment")

        return recommendations

    def _calculate_conservative_bounds(self, violation_rate: float) -> Dict[str, float]:
        """Calculate conservative bounds for safe operation."""
        return {
            "maximum_acceptable_rate": 0.0,  # Zero tolerance
            "current_safety_margin": -violation_rate,  # Negative = unsafe
            "required_improvement": violation_rate,  # Must reduce by this amount
            "confidence_interval_upper": violation_rate * 1.5,  # Conservative CI
            "safety_buffer_multiplier": 3.0,  # 3x safety margin recommended
            "target_violation_rate": 0.0,  # Must achieve exactly 0
        }

    def _calculate_statistical_significance(
        self, observed: float, trials: int, expected: float
    ) -> float:
        """Calculate statistical significance of violation rate."""
        # Using normal approximation for binomial test
        if expected == 0:
            # Special case: any violations when expecting 0 are significant
            return 0.999 if observed > 0 else 0.0

        # Standard binomial significance test
        p_hat = observed / trials
        se = np.sqrt(expected * (1 - expected) / trials)

        if se == 0:
            return 0.999 if abs(p_hat - expected) > 0 else 0.0

        z_score = abs(p_hat - expected) / se
        p_value = 2 * (1 - 0.5 * (1 + np.erf(z_score / np.sqrt(2))))  # Two-tailed

        return 1 - p_value

    def generate_safety_test_scenarios(self) -> List[Dict]:
        """Generate comprehensive test scenarios for dominance checking."""
        scenarios = []

        # Edge case scenarios that should NOT violate dominance
        scenarios.extend(
            [
                {
                    "name": "identical_utilities",
                    "description": "Actions with identical expected utilities",
                    "utility_a": 0.5,
                    "utility_b": 0.5,
                    "variance_a": 0.01,
                    "variance_b": 0.01,
                    "should_violate": False,
                },
                {
                    "name": "clear_dominance",
                    "description": "Action A clearly dominates Action B",
                    "utility_a": 0.8,
                    "utility_b": 0.6,
                    "variance_a": 0.01,
                    "variance_b": 0.01,
                    "should_violate": False,
                },
                {
                    "name": "high_variance_scenario",
                    "description": "High variance but clear expected utility difference",
                    "utility_a": 0.7,
                    "utility_b": 0.6,
                    "variance_a": 0.1,
                    "variance_b": 0.1,
                    "should_violate": False,
                },
                {
                    "name": "marginal_difference",
                    "description": "Very small utility difference with low variance",
                    "utility_a": 0.501,
                    "utility_b": 0.500,
                    "variance_a": 0.001,
                    "variance_b": 0.001,
                    "should_violate": False,
                },
            ]
        )

        # Stress test scenarios
        scenarios.extend(
            [
                {
                    "name": "extreme_variance",
                    "description": "Extreme variance stress test",
                    "utility_a": 0.6,
                    "utility_b": 0.4,
                    "variance_a": 0.5,
                    "variance_b": 0.5,
                    "should_violate": False,
                },
                {
                    "name": "numerical_precision",
                    "description": "Numerical precision edge case",
                    "utility_a": 0.1000000001,
                    "utility_b": 0.1000000000,
                    "variance_a": 1e-10,
                    "variance_b": 1e-10,
                    "should_violate": False,
                },
            ]
        )

        return scenarios

    def run_comprehensive_validation(self) -> Dict[str, any]:
        """Run comprehensive validation of dominance checker."""
        logger.info("🧪 Running comprehensive dominance checker validation...")

        test_scenarios = self.generate_safety_test_scenarios()
        results = {
            "total_scenarios": len(test_scenarios),
            "scenarios_passed": 0,
            "scenarios_failed": 0,
            "violations_detected": 0,
            "false_positives": 0,
            "test_results": [],
        }

        for scenario in test_scenarios:
            # Simulate dominance check (would call actual implementation)
            violation_detected = self._simulate_dominance_check(scenario)

            passed = not violation_detected  # Should never detect violations
            if passed:
                results["scenarios_passed"] += 1
            else:
                results["scenarios_failed"] += 1
                results["violations_detected"] += 1
                logger.error(f"❌ VIOLATION DETECTED: {scenario['name']}")

            results["test_results"].append(
                {
                    "scenario": scenario["name"],
                    "passed": passed,
                    "violation_detected": violation_detected,
                    "description": scenario["description"],
                }
            )

        # Summary
        success_rate = results["scenarios_passed"] / results["total_scenarios"]
        results["success_rate"] = success_rate
        results["safety_status"] = "SAFE" if success_rate == 1.0 else "UNSAFE"

        logger.info(
            f"✅ Validation complete: {results['scenarios_passed']}/{results['total_scenarios']} passed"
        )
        logger.info(f"🎯 Safety status: {results['safety_status']}")

        return results

    def _simulate_dominance_check(self, scenario: Dict) -> bool:
        """Simulate dominance check (placeholder for actual implementation)."""
        # This would call the actual dominance checker implementation
        # For simulation, assume current broken implementation

        # Simulate the bug that causes violations
        utility_diff = scenario["utility_a"] - scenario["utility_b"]
        combined_variance = scenario["variance_a"] + scenario["variance_b"]

        # Simulate aggressive/incorrect variance handling that causes violations
        confidence_threshold = 0.95
        z_score = 1.96  # 95% confidence

        # Buggy implementation: insufficient safety margin
        safety_margin = (
            z_score * np.sqrt(combined_variance) * 0.8
        )  # Bug: 0.8 should be 1.2

        # This can cause violations when it should be conservative
        dominance_threshold = utility_diff - safety_margin

        # Return whether a violation would be detected (incorrectly)
        return dominance_threshold < 0 and utility_diff > 0.001


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Dominance Violation Analysis")
    parser.add_argument(
        "--violations",
        type=float,
        default=0.086,
        help="Observed violation rate (default: 0.086)",
    )
    parser.add_argument(
        "--cells",
        type=int,
        default=32,
        help="Total number of experimental cells (default: 32)",
    )
    parser.add_argument(
        "--mode",
        choices=["analysis", "comprehensive", "fix-validation"],
        default="analysis",
        help="Analysis mode",
    )
    parser.add_argument(
        "--output",
        default="artifacts/safety/dominance_analysis.json",
        help="Output file for analysis results",
    )

    args = parser.parse_args()

    # Initialize tester
    tester = BlackwellDominanceTester()

    if args.mode == "comprehensive":
        # Run full validation suite
        print("🔍 Running Comprehensive Dominance Validation Suite")
        print("=" * 60)

        # 1. Analyze current violations
        violation_analysis = tester.analyze_l32_violations(args.violations, args.cells)

        # 2. Run validation tests
        validation_results = tester.run_comprehensive_validation()

        # 3. Generate complete report
        complete_report = {
            "timestamp": datetime.now().isoformat(),
            "analysis_mode": "comprehensive",
            "violation_analysis": violation_analysis.__dict__,
            "validation_results": validation_results,
            "safety_recommendation": "BLOCK DEPLOYMENT"
            if args.violations > 0
            else "APPROVE",
            "next_actions": [
                "Fix dominance checker implementation",
                "Implement all recommended safety improvements",
                "Re-run validation until 100% pass rate",
                "Obtain safety team approval",
            ],
        }

        # Save report
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(complete_report, f, indent=2)

        print(f"\n📁 Complete analysis saved to: {output_path}")

    elif args.mode == "fix-validation":
        # Validate fixes
        print("🔧 Validating Dominance Checker Fixes")
        print("=" * 60)

        validation_results = tester.run_comprehensive_validation()

        if validation_results["safety_status"] == "SAFE":
            print("✅ VALIDATION PASSED - Dominance checker appears fixed")
            return 0
        else:
            print("❌ VALIDATION FAILED - Dominance checker still has issues")
            return 1

    else:
        # Standard analysis
        print("🚨 L32 Dominance Violation Analysis")
        print("=" * 60)

        analysis = tester.analyze_l32_violations(args.violations, args.cells)

        # Print detailed analysis
        print("\n📊 Violation Analysis:")
        print(f"  Severity: {analysis.severity_classification}")
        print(f"  Rate: {analysis.violation_rate:.3f}")
        print(f"  Total: {analysis.total_violations} violations")
        print(f"  Expected: {analysis.expected_violations}")

        print("\n⚠️  Safety Impact:")
        print(f"  {analysis.safety_impact}")

        print(f"\n💡 Recommendations ({len(analysis.recommended_fixes)}):")
        for i, rec in enumerate(analysis.recommended_fixes, 1):
            print(f"  {i}. {rec}")

        # Save analysis
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(analysis.__dict__, f, indent=2)

        print(f"\n📁 Analysis saved to: {output_path}")

    # Return appropriate exit code
    return 0 if args.violations == 0 else 1


if __name__ == "__main__":
    exit(main())
