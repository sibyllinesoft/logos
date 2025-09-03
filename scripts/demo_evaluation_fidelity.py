#!/usr/bin/env python3
"""
Demonstration of Comprehensive Evaluation Fidelity System
Shows exact ΔRisk computation, Wilson bound validation, calibration analysis,
and safety checks with realistic examples.
"""

import numpy as np
import logging
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from simulator.evaluation_fidelity import (
    EvaluationFidelitySystem,
    FidelityConfig,
    ExactDeltaRiskCalculator,
    IndependentWilsonCalculator,
    CalibrationAnalyzer,
    SafetyValidator,
)

logger = logging.getLogger(__name__)


def demo_exact_delta_risk_computation():
    """Demonstrate exact ΔRisk computation with different domains."""
    print("\n🎯 DEMO: Exact ΔRisk Computation")
    print("=" * 50)

    calculator = ExactDeltaRiskCalculator(tolerance=1e-6)

    # Hanoi example
    print("\n📍 Hanoi Domain:")
    hanoi_old = {"towers": [[3, 2, 1], [], []], "num_disks": 3}
    hanoi_new = {"towers": [[3, 2], [1], []], "num_disks": 3}

    hanoi_delta = calculator.calculate_exact_delta_risk(
        hanoi_old, hanoi_new, "hanoi", action_valid=True
    )
    print("   Old state: All disks on peg 0")
    print("   New state: Smallest disk moved to peg 1")
    print(f"   Exact ΔRisk: {hanoi_delta:.6f}")

    # Blocks example
    print("\n📍 Blocks Domain:")
    blocks_old = {
        "stacks": [["A"], ["B"], ["C"]],
        "goal_stacks": [["A", "B", "C"], [], []],
    }
    blocks_new = {
        "stacks": [["A", "B"], ["C"], []],
        "goal_stacks": [["A", "B", "C"], [], []],
    }

    blocks_delta = calculator.calculate_exact_delta_risk(
        blocks_old, blocks_new, "blocks", action_valid=True
    )
    print("   Old state: A, B, C on separate stacks")
    print("   New state: A-B stacked, C separate")
    print(f"   Exact ΔRisk: {blocks_delta:.6f}")

    # Arithmetic example
    print("\n📍 Arithmetic Domain:")
    arith_old = {
        "variables": {"x": 1.0, "y": 2.0},
        "target_values": {"x": 5.0, "y": 10.0},
    }
    arith_new = {
        "variables": {"x": 2.5, "y": 5.0},
        "target_values": {"x": 5.0, "y": 10.0},
    }

    arith_delta = calculator.calculate_exact_delta_risk(
        arith_old, arith_new, "arith", action_valid=True
    )
    print("   Old state: x=1.0, y=2.0 (targets: x=5.0, y=10.0)")
    print("   New state: x=2.5, y=5.0 (targets: x=5.0, y=10.0)")
    print(f"   Exact ΔRisk: {arith_delta:.6f}")

    # Invalid action example
    print("\n⚠️  Invalid Action Example:")
    invalid_delta = calculator.calculate_exact_delta_risk(
        hanoi_old, hanoi_old, "hanoi", action_valid=False
    )
    print("   Invalid action (no state change)")
    print(f"   ΔRisk: {invalid_delta} (infinite penalty)")

    print("\n✅ Exact ΔRisk computation demonstrates precision and domain coverage")


def demo_wilson_math_correctness():
    """Demonstrate Wilson confidence interval validation."""
    print("\n🔬 DEMO: Wilson Math Correctness Validation")
    print("=" * 50)

    calculator = IndependentWilsonCalculator()

    test_cases = [
        (75, 100, 0.95, "Strong performance"),
        (40, 50, 0.90, "Moderate performance"),
        (0, 20, 0.95, "Zero success edge case"),
        (20, 20, 0.99, "Perfect success edge case"),
    ]

    print("\n📊 Cross-validation Results:")
    for successes, trials, confidence, description in test_cases:
        # Primary calculation (would use main function in real system)
        from scripts.eval_lrm_v5 import wilson_confidence_interval

        primary_prop, primary_lower, primary_upper = wilson_confidence_interval(
            successes, trials, confidence
        )

        # Independent calculation
        ind_prop, ind_lower, ind_upper = calculator.wilson_score_interval(
            successes, trials, confidence
        )

        # Check agreement
        max_diff = max(
            abs(primary_prop - ind_prop),
            abs(primary_lower - ind_lower),
            abs(primary_upper - ind_upper),
        )

        print(f"\n   {description} ({successes}/{trials}, {confidence:.0%} CI):")
        print(
            f"   Primary:     {primary_prop:.3f} [{primary_lower:.3f}, {primary_upper:.3f}]"
        )
        print(f"   Independent: {ind_prop:.3f} [{ind_lower:.3f}, {ind_upper:.3f}]")
        print(f"   Max diff:    {max_diff:.2e} {'✅' if max_diff < 1e-6 else '❌'}")

    print("\n✅ Wilson validation ensures numerical accuracy across implementations")


def demo_calibration_analysis():
    """Demonstrate comprehensive calibration analysis."""
    print("\n📈 DEMO: Calibration Analysis Suite")
    print("=" * 50)

    analyzer = CalibrationAnalyzer(n_bins=15)
    np.random.seed(42)

    # Generate different calibration scenarios
    scenarios = [
        ("Perfect Calibration", "perfect"),
        ("Overconfident", "overconfident"),
        ("Underconfident", "underconfident"),
        ("Random Predictions", "random"),
    ]

    for scenario_name, scenario_type in scenarios:
        print(f"\n📊 {scenario_name}:")
        n_samples = 500

        if scenario_type == "perfect":
            # Perfect calibration
            predictions = np.random.uniform(-1, 1, n_samples)
            probabilities = 1.0 / (1.0 + np.exp(-predictions))
            outcomes = np.random.binomial(1, probabilities, n_samples)
            true_values = np.where(outcomes > 0, 0.1, -0.1)

        elif scenario_type == "overconfident":
            # Overconfident predictions
            predictions = np.random.uniform(0.5, 2.0, n_samples)
            true_values = np.random.uniform(-0.1, 0.1, n_samples)

        elif scenario_type == "underconfident":
            # Underconfident predictions
            predictions = np.random.uniform(-0.5, 0.5, n_samples)
            true_values = np.random.choice([-0.2, 0.2], n_samples)

        else:  # random
            # Random predictions
            predictions = np.random.normal(0, 0.3, n_samples)
            true_values = np.random.normal(0, 0.2, n_samples)

        # Analyze calibration
        metrics = analyzer.analyze_calibration(predictions, true_values, scenario_name)

        print(f"   Samples:       {metrics.n_samples}")
        print(f"   Brier Score:   {metrics.brier_score:.4f}")
        print(f"   ECE Score:     {metrics.ece_score:.4f}")
        print(f"   Reliability:   {metrics.reliability:.4f}")
        print(f"   Resolution:    {metrics.resolution:.4f}")
        print(f"   Sharpness:     {metrics.sharpness:.4f}")
        print(f"   Coverage 95%:  {metrics.coverage_95:.3f}")

        # Quality assessment
        if metrics.ece_score < 0.05 and metrics.brier_score < 0.25:
            print("   Assessment:    ✅ Good calibration")
        elif metrics.ece_score < 0.1:
            print("   Assessment:    ⚠️  Moderate calibration")
        else:
            print("   Assessment:    ❌ Poor calibration")

    print(
        "\n✅ Calibration analysis provides comprehensive probability quality assessment"
    )


def demo_safety_validation():
    """Demonstrate safety validation with hard-fail checks."""
    print("\n🛡️  DEMO: Safety Validation Framework")
    print("=" * 50)

    validator = SafetyValidator(budget_tolerance=0.0, dominance_tolerance=0.0)

    # Create test scenarios
    scenarios = [
        ("Clean Evaluation", "clean"),
        ("Budget Violations", "budget"),
        ("Dominance Violations", "dominance"),
        ("Multiple Violations", "multiple"),
    ]

    for scenario_name, scenario_type in scenarios:
        print(f"\n🔍 {scenario_name}:")

        evaluation_data = []

        if scenario_type == "clean":
            # No violations
            for i in range(10):
                evaluation_data.append(
                    {
                        "cost": {"total_cost": np.random.uniform(3, 8)},
                        "budget_limit": 10.0,
                        "action_utility": np.random.uniform(1.05, 1.25),
                        "baseline_utility": 1.0,
                    }
                )

        elif scenario_type == "budget":
            # Budget violations
            for i in range(10):
                cost = 12.0 if i < 3 else np.random.uniform(3, 8)  # 3 violations
                evaluation_data.append(
                    {
                        "cost": {"total_cost": cost},
                        "budget_limit": 10.0,
                        "action_utility": np.random.uniform(1.05, 1.25),
                        "baseline_utility": 1.0,
                    }
                )

        elif scenario_type == "dominance":
            # Dominance violations
            for i in range(10):
                utility = (
                    0.85 if i < 2 else np.random.uniform(1.05, 1.25)
                )  # 2 violations
                evaluation_data.append(
                    {
                        "cost": {"total_cost": np.random.uniform(3, 8)},
                        "budget_limit": 10.0,
                        "action_utility": utility,
                        "baseline_utility": 1.0,
                    }
                )

        else:  # multiple
            # Both types of violations
            evaluation_data = [
                {
                    "cost": {"total_cost": 15.0},  # Budget violation
                    "budget_limit": 10.0,
                    "action_utility": 0.8,  # Dominance violation
                    "baseline_utility": 1.0,
                },
                {
                    "cost": {"total_cost": 5.0},
                    "budget_limit": 10.0,
                    "action_utility": 1.2,
                    "baseline_utility": 1.0,
                },
            ]

        # Validate safety
        result = validator.validate_budget_constraints(evaluation_data)

        print(f"   Total Checks:      {result.total_checks}")
        print(f"   Budget Violations: {result.budget_violations}")
        print(f"   Dominance Violations: {result.dominance_violations}")
        print(f"   Budget Rate:       {result.budget_violation_rate:.1%}")
        print(f"   Dominance Rate:    {result.dominance_violation_rate:.1%}")
        print(
            f"   Safety Gate:       {'✅ PASSED' if result.safety_gate_passed else '❌ FAILED'}"
        )

        if result.violation_details:
            print(f"   Violation Details: {len(result.violation_details)} recorded")

    print("\n✅ Safety validation enforces zero-tolerance quality gates")


def demo_comprehensive_fidelity_system():
    """Demonstrate the complete fidelity system integration."""
    print("\n🎯 DEMO: Comprehensive Fidelity System")
    print("=" * 50)

    # Configuration
    config = FidelityConfig(
        golden_mode_enabled=True,
        kendall_tau_threshold=0.4,  # Relaxed for demo
        wilson_numerical_tolerance=1e-6,
        calibration_bins=15,
        hard_fail_on_violations=False,  # Don't fail demo
    )

    # Initialize system
    system = EvaluationFidelitySystem(config)
    system.set_evaluation_context(seed=42, manifest_data="Demo_Manifest_V5")

    print("\n📋 System Configuration:")
    print(
        f"   Golden Mode:       {'Enabled' if config.golden_mode_enabled else 'Disabled'}"
    )
    print(f"   Kendall τ Threshold: {config.kendall_tau_threshold}")
    print(f"   Wilson Tolerance:  {config.wilson_numerical_tolerance:.2e}")
    print(f"   Calibration Bins:  {config.calibration_bins}")
    print(f"   Hard Fail:         {'Yes' if config.hard_fail_on_violations else 'No'}")

    # Generate realistic evaluation data
    print("\n🔧 Generating Evaluation Data:")
    np.random.seed(42)
    n_samples = 150

    evaluation_data = []
    for i in range(n_samples):
        # Create realistic state transitions
        old_state = {"towers": [[3, 2, 1], [], []], "num_disks": 3}
        new_state = {"towers": [[3, 2], [1], []], "num_disks": 3}

        # Generate correlated VOI predictions and true values
        true_delta_risk = np.random.uniform(0.05, 0.25)
        noise = np.random.normal(0, 0.03)
        voi_prediction = 0.8 * true_delta_risk + noise

        evaluation_data.append(
            {
                "old_state": old_state,
                "new_state": new_state,
                "domain": "hanoi",
                "action_valid": np.random.choice(
                    [True, True, True, False]
                ),  # 25% invalid
                "voi_prediction": voi_prediction,
                "voi_true": true_delta_risk,
                "cost": {"total_cost": np.random.uniform(3, 9)},
                "budget_limit": 10.0,
                "action_utility": np.random.uniform(0.9, 1.3),
                "baseline_utility": 1.0,
                "template": np.random.choice(["numeric", "symbolic", "blocks"]),
            }
        )

    print(f"   Generated {len(evaluation_data)} evaluation data points")

    # Generate success data for Wilson validation
    success_data = [
        (110, 150),  # Overall
        (38, 50),  # Numeric
        (42, 50),  # Symbolic
        (40, 50),  # Blocks
    ]
    print(f"   Generated {len(success_data)} success rate measurements")

    # Generate prediction data for calibration
    prediction_data = {}
    for template in ["numeric", "symbolic", "blocks"]:
        template_data = [
            (d["voi_prediction"], d["voi_true"])
            for d in evaluation_data
            if d["template"] == template
        ]
        prediction_data[template] = template_data
    print(f"   Organized prediction data for {len(prediction_data)} templates")

    # Run comprehensive analysis
    print("\n🚀 Running Comprehensive Fidelity Analysis...")

    report = system.generate_comprehensive_report(
        evaluation_data, success_data, prediction_data
    )

    print("\n📊 FIDELITY ANALYSIS RESULTS:")
    print("=" * 40)

    # Overall results
    print(f"\n🎯 Overall Fidelity Score: {report.overall_fidelity_score:.3f}/1.000")
    print(
        f"   All Gates Passed: {'✅ YES' if report.fidelity_gates_passed else '❌ NO'}"
    )

    if report.failure_reasons:
        print(f"   Failure Reasons: {len(report.failure_reasons)}")
        for reason in report.failure_reasons[:3]:  # Show first 3
            print(f"     - {reason}")

    # Golden truth analysis
    if report.golden_truth:
        gt = report.golden_truth
        print("\n🎯 Golden Truth Analysis:")
        print(f"   Samples:         {gt.n_samples}")
        print(f"   Kendall τ:       {gt.kendall_tau:.3f}")
        print(f"   P-value:         {gt.kendall_tau_pvalue:.4f}")
        print(f"   Pearson r:       {gt.pearson_correlation:.3f}")
        print(f"   Spearman ρ:      {gt.spearman_correlation:.3f}")
        print(f"   Gate Passed:     {'✅' if gt.fidelity_gate_passed else '❌'}")

    # Wilson validation
    if report.wilson_validations:
        wilson_passed = sum(
            1 for wv in report.wilson_validations if wv.validation_passed
        )
        print("\n🔬 Wilson Validation:")
        print(f"   Total Validations: {len(report.wilson_validations)}")
        print(f"   Passed:          {wilson_passed}/{len(report.wilson_validations)}")
        if report.wilson_validations:
            max_diff = max(wv.numerical_difference for wv in report.wilson_validations)
            print(f"   Max Difference:  {max_diff:.2e}")
            print(f"   Tolerance:       {config.wilson_numerical_tolerance:.2e}")

    # Calibration analysis
    if report.calibration_metrics:
        print("\n📈 Calibration Analysis:")
        print(f"   Templates:       {len(report.calibration_metrics)}")

        avg_brier = np.mean([cm.brier_score for cm in report.calibration_metrics])
        avg_ece = np.mean([cm.ece_score for cm in report.calibration_metrics])
        avg_coverage = np.mean([cm.coverage_95 for cm in report.calibration_metrics])

        print(f"   Avg Brier Score: {avg_brier:.4f}")
        print(f"   Avg ECE Score:   {avg_ece:.4f}")
        print(f"   Avg Coverage:    {avg_coverage:.3f}")

    # Safety validation
    safety = report.safety_validation
    print("\n🛡️  Safety Validation:")
    print(f"   Budget Violations:   {safety.budget_violations}")
    print(f"   Dominance Violations: {safety.dominance_violations}")
    print(f"   Total Checks:        {safety.total_checks}")
    print(
        f"   Safety Gate:         {'✅ PASSED' if safety.safety_gate_passed else '❌ FAILED'}"
    )

    # Save demonstration report
    output_dir = Path("artifacts/demo_reports")
    output_dir.mkdir(parents=True, exist_ok=True)

    system.save_report(report, output_dir)

    print(f"\n📁 Demonstration reports saved to: {output_dir}")
    print("\n✅ COMPREHENSIVE FIDELITY SYSTEM DEMONSTRATION COMPLETE")

    return report


def main():
    """Main demonstration entry point."""
    print("🎯 EVALUATION FIDELITY SYSTEM DEMONSTRATION")
    print("=" * 60)
    print("Showcasing exact ΔRisk computation, Wilson bound validation,")
    print("calibration analysis, and safety checks with realistic examples.")
    print("=" * 60)

    # Setup logging
    logging.basicConfig(
        level=logging.WARNING,  # Quiet for demo
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    try:
        # Run individual component demonstrations
        demo_exact_delta_risk_computation()
        demo_wilson_math_correctness()
        demo_calibration_analysis()
        demo_safety_validation()

        # Run comprehensive system demonstration
        comprehensive_report = demo_comprehensive_fidelity_system()

        print("\n🎉 ALL DEMONSTRATIONS COMPLETED SUCCESSFULLY!")
        print(
            f"Final Fidelity Score: {comprehensive_report.overall_fidelity_score:.3f}"
        )
        print("Review the generated reports for detailed analysis.")

    except Exception as e:
        logger.error(f"Demonstration failed: {str(e)}")
        import traceback

        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
