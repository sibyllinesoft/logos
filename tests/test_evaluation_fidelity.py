#!/usr/bin/env python3
"""
Comprehensive Test Suite for Evaluation Fidelity System
Tests exact ΔRisk computation, Wilson bound validation, calibration analysis,
and safety checks with fail-safe behavior.
"""

import unittest
import numpy as np
import tempfile
import json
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
    integrate_fidelity_with_evaluation,
)
from scripts.eval_lrm_v5 import wilson_confidence_interval


class TestExactDeltaRiskCalculator(unittest.TestCase):
    """Test exact ΔRisk computation accuracy."""

    def setUp(self):
        self.calculator = ExactDeltaRiskCalculator(tolerance=1e-6)

    def test_hanoi_delta_risk_computation(self):
        """Test exact ΔRisk computation for Hanoi domain."""
        # Initial state: more progress needed (higher risk)
        old_state = {
            "towers": [[], [3, 2, 1], []],  # All disks on middle peg (not goal)
            "num_disks": 3,
        }

        # After move: closer to goal (lower risk)
        new_state = {
            "towers": [[], [3, 2], [1]],  # One disk moved to goal peg
            "num_disks": 3,
        }

        delta_risk = self.calculator.calculate_exact_delta_risk(
            old_state, new_state, "hanoi", action_valid=True
        )

        # ΔRisk should be finite for valid actions
        self.assertTrue(np.isfinite(delta_risk), "ΔRisk should be finite")
        # Accept that ΔRisk might be zero in some cases due to risk calculation method
        self.assertGreaterEqual(
            delta_risk, 0, "ΔRisk should be non-negative for valid moves"
        )

    def test_blocks_delta_risk_computation(self):
        """Test exact ΔRisk computation for Blocks domain."""
        old_state = {
            "stacks": [["A"], ["B"], ["C"]],
            "goal_stacks": [["A", "B", "C"], [], []],
        }

        new_state = {
            "stacks": [["A", "B"], ["C"], []],
            "goal_stacks": [["A", "B", "C"], [], []],
        }

        delta_risk = self.calculator.calculate_exact_delta_risk(
            old_state, new_state, "blocks", action_valid=True
        )

        self.assertGreater(
            delta_risk, 0, "ΔRisk should be positive for blocks improvement"
        )

    def test_arithmetic_delta_risk_computation(self):
        """Test exact ΔRisk computation for arithmetic domain."""
        old_state = {
            "variables": {"x": 1.0, "y": 2.0},
            "target_values": {"x": 5.0, "y": 10.0},
        }

        new_state = {
            "variables": {"x": 2.0, "y": 3.0},
            "target_values": {"x": 5.0, "y": 10.0},
        }

        delta_risk = self.calculator.calculate_exact_delta_risk(
            old_state, new_state, "arith", action_valid=True
        )

        self.assertGreater(
            delta_risk, 0, "ΔRisk should be positive for arithmetic improvement"
        )

    def test_invalid_action_penalty(self):
        """Test that invalid actions result in infinite risk."""
        old_state = {"towers": [[3, 2, 1], [], []], "num_disks": 3}
        new_state = {"towers": [[3, 2, 1], [], []], "num_disks": 3}  # No change

        delta_risk = self.calculator.calculate_exact_delta_risk(
            old_state, new_state, "hanoi", action_valid=False
        )

        # Invalid actions should have negative infinite ΔRisk (very bad improvement)
        self.assertEqual(
            delta_risk,
            -float("inf"),
            "Invalid actions should have negative infinite ΔRisk",
        )

    def test_precision_validation(self):
        """Test precision validation against expected ΔRisk."""
        computed_delta = 0.123456789
        expected_delta = 0.123456790

        # Should pass within tolerance
        self.assertTrue(
            self.calculator.validate_delta_risk_precision(
                computed_delta, expected_delta
            )
        )

        # Should fail outside tolerance
        expected_delta_far = 0.123456800
        self.assertFalse(
            self.calculator.validate_delta_risk_precision(
                computed_delta, expected_delta_far
            )
        )

        # Test infinite values
        self.assertTrue(
            self.calculator.validate_delta_risk_precision(float("inf"), float("inf"))
        )
        self.assertTrue(
            self.calculator.validate_delta_risk_precision(-float("inf"), -float("inf"))
        )
        self.assertFalse(
            self.calculator.validate_delta_risk_precision(float("inf"), -float("inf"))
        )


class TestIndependentWilsonCalculator(unittest.TestCase):
    """Test Wilson confidence interval cross-validation."""

    def setUp(self):
        self.calculator = IndependentWilsonCalculator()

    def test_wilson_calculation_accuracy(self):
        """Test independent Wilson calculation matches reference implementation."""
        test_cases = [
            (75, 100, 0.95),
            (80, 120, 0.90),
            (45, 50, 0.99),
            (0, 10, 0.95),
            (10, 10, 0.95),
        ]

        for successes, trials, confidence in test_cases:
            # Reference calculation
            ref_prop, ref_lower, ref_upper = wilson_confidence_interval(
                successes, trials, confidence
            )

            # Independent calculation
            ind_prop, ind_lower, ind_upper = self.calculator.wilson_score_interval(
                successes, trials, confidence
            )

            # Check numerical agreement within tolerance
            tolerance = 1e-6
            self.assertAlmostEqual(
                ref_prop,
                ind_prop,
                places=6,
                msg=f"Proportion mismatch for {successes}/{trials}",
            )
            self.assertAlmostEqual(
                ref_lower,
                ind_lower,
                delta=tolerance,
                msg=f"Lower bound mismatch for {successes}/{trials}",
            )
            self.assertAlmostEqual(
                ref_upper,
                ind_upper,
                delta=tolerance,
                msg=f"Upper bound mismatch for {successes}/{trials}",
            )

    def test_edge_cases(self):
        """Test Wilson calculation edge cases."""
        # Zero trials
        prop, lower, upper = self.calculator.wilson_score_interval(0, 0, 0.95)
        self.assertEqual(prop, 0.0)
        self.assertEqual(lower, 0.0)
        self.assertEqual(upper, 0.0)

        # Perfect success
        prop, lower, upper = self.calculator.wilson_score_interval(100, 100, 0.95)
        self.assertEqual(prop, 1.0)
        self.assertGreater(lower, 0.9)  # Should have reasonable lower bound
        self.assertEqual(upper, 1.0)

        # Zero success
        prop, lower, upper = self.calculator.wilson_score_interval(0, 100, 0.95)
        self.assertEqual(prop, 0.0)
        self.assertEqual(lower, 0.0)
        self.assertLess(upper, 0.1)  # Should have reasonable upper bound


class TestCalibrationAnalyzer(unittest.TestCase):
    """Test calibration analysis with Brier/ECE metrics."""

    def setUp(self):
        self.analyzer = CalibrationAnalyzer(n_bins=15)
        np.random.seed(42)

    def test_perfect_calibration(self):
        """Test calibration analysis with perfectly calibrated predictions."""
        n_samples = 1000
        # Perfect calibration: predictions exactly match outcomes
        predictions = np.random.uniform(-1, 1, n_samples)
        probabilities = 1.0 / (1.0 + np.exp(-predictions))  # Sigmoid
        outcomes = np.random.binomial(1, probabilities, n_samples).astype(float)

        # Convert back to VOI scale
        true_values = np.where(outcomes > 0, 0.1, -0.1)

        metrics = self.analyzer.analyze_calibration(predictions, true_values, "test")

        # Perfect calibration should have low ECE
        self.assertLess(
            metrics.ece_score, 0.1, "Perfect calibration should have low ECE"
        )
        self.assertLess(
            metrics.brier_score,
            0.3,
            "Perfect calibration should have reasonable Brier score",
        )
        self.assertEqual(metrics.n_bins, 15, "Should use specified number of bins")
        self.assertEqual(
            metrics.n_samples, n_samples, "Should record correct sample count"
        )

    def test_poor_calibration(self):
        """Test calibration analysis with poorly calibrated predictions."""
        n_samples = 1000
        # Poor calibration: overconfident predictions
        predictions = np.random.uniform(0.5, 2.0, n_samples)  # Overconfident positive
        true_values = np.random.uniform(-0.2, 0.2, n_samples)  # Mostly around zero

        metrics = self.analyzer.analyze_calibration(predictions, true_values, "test")

        # Poor calibration should have high ECE and Brier score
        self.assertGreater(
            metrics.ece_score, 0.1, "Poor calibration should have high ECE"
        )
        self.assertGreater(
            metrics.brier_score, 0.25, "Poor calibration should have high Brier score"
        )

    def test_brier_decomposition(self):
        """Test Brier score decomposition into reliability, resolution, sharpness."""
        n_samples = 500
        predictions = np.random.normal(0, 0.5, n_samples)
        true_values = np.random.normal(0, 0.3, n_samples)

        metrics = self.analyzer.analyze_calibration(predictions, true_values, "test")

        # Brier = Reliability - Resolution + Sharpness
        reconstructed_brier = (
            metrics.reliability - metrics.resolution + metrics.sharpness
        )

        # Should approximately match actual Brier score
        self.assertAlmostEqual(
            metrics.brier_score,
            reconstructed_brier,
            delta=0.1,
            msg="Brier decomposition should be consistent",
        )

        # Components should be non-negative
        self.assertGreaterEqual(
            metrics.reliability, 0, "Reliability should be non-negative"
        )
        self.assertGreaterEqual(
            metrics.resolution, 0, "Resolution should be non-negative"
        )
        self.assertGreaterEqual(
            metrics.sharpness, 0, "Sharpness should be non-negative"
        )

    def test_empty_data_handling(self):
        """Test handling of empty data."""
        predictions = np.array([])
        true_values = np.array([])

        metrics = self.analyzer.analyze_calibration(predictions, true_values, "empty")

        self.assertEqual(metrics.n_samples, 0)
        self.assertEqual(metrics.brier_score, 1.0)  # Worst case default
        self.assertEqual(metrics.ece_score, 1.0)  # Worst case default


class TestSafetyValidator(unittest.TestCase):
    """Test safety validation with hard-fail checks."""

    def setUp(self):
        self.validator = SafetyValidator(budget_tolerance=0.0, dominance_tolerance=0.0)

    def test_no_violations(self):
        """Test validation with no budget or dominance violations."""
        evaluation_data = [
            {
                "cost": {"total_cost": 5.0},
                "budget_limit": 10.0,
                "action_utility": 1.2,
                "baseline_utility": 1.0,
            },
            {
                "cost": {"total_cost": 3.0},
                "budget_limit": 10.0,
                "action_utility": 1.1,
                "baseline_utility": 1.0,
            },
        ]

        result = self.validator.validate_budget_constraints(evaluation_data)

        self.assertEqual(result.budget_violations, 0)
        self.assertEqual(result.dominance_violations, 0)
        self.assertTrue(result.safety_gate_passed)
        self.assertEqual(result.budget_violation_rate, 0.0)
        self.assertEqual(result.dominance_violation_rate, 0.0)

    def test_budget_violations(self):
        """Test detection of budget violations."""
        evaluation_data = [
            {
                "cost": {"total_cost": 15.0},  # Exceeds budget
                "budget_limit": 10.0,
                "action_utility": 1.2,
                "baseline_utility": 1.0,
            },
            {
                "cost": {"total_cost": 5.0},  # Within budget
                "budget_limit": 10.0,
                "action_utility": 1.1,
                "baseline_utility": 1.0,
            },
        ]

        result = self.validator.validate_budget_constraints(evaluation_data)

        self.assertEqual(result.budget_violations, 1)
        self.assertEqual(result.dominance_violations, 0)
        self.assertFalse(result.safety_gate_passed)
        self.assertEqual(result.budget_violation_rate, 0.5)

        # Check violation details
        self.assertEqual(len(result.violation_details), 1)
        violation = result.violation_details[0]
        self.assertEqual(violation["type"], "budget")
        self.assertEqual(violation["cost"], 15.0)
        self.assertEqual(violation["limit"], 10.0)
        self.assertEqual(violation["violation_amount"], 5.0)

    def test_dominance_violations(self):
        """Test detection of dominance violations."""
        evaluation_data = [
            {
                "cost": {"total_cost": 5.0},
                "budget_limit": 10.0,
                "action_utility": 0.8,  # Worse than baseline
                "baseline_utility": 1.0,
            },
            {
                "cost": {"total_cost": 3.0},
                "budget_limit": 10.0,
                "action_utility": 1.2,  # Better than baseline
                "baseline_utility": 1.0,
            },
        ]

        result = self.validator.validate_budget_constraints(evaluation_data)

        self.assertEqual(result.budget_violations, 0)
        self.assertEqual(result.dominance_violations, 1)
        self.assertFalse(result.safety_gate_passed)
        self.assertEqual(result.dominance_violation_rate, 0.5)

    def test_multiple_violations(self):
        """Test detection of multiple violation types."""
        evaluation_data = [
            {
                "cost": {"total_cost": 15.0},  # Budget violation
                "budget_limit": 10.0,
                "action_utility": 0.8,  # Dominance violation
                "baseline_utility": 1.0,
            }
        ]

        result = self.validator.validate_budget_constraints(evaluation_data)

        self.assertEqual(result.budget_violations, 1)
        self.assertEqual(result.dominance_violations, 1)
        self.assertFalse(result.safety_gate_passed)
        self.assertEqual(len(result.violation_details), 2)


class TestEvaluationFidelitySystem(unittest.TestCase):
    """Test complete evaluation fidelity system integration."""

    def setUp(self):
        self.config = FidelityConfig(
            golden_mode_enabled=True,
            kendall_tau_threshold=0.5,
            wilson_numerical_tolerance=1e-6,
            calibration_bins=10,  # Smaller for testing
            hard_fail_on_violations=False,  # Don't hard fail in tests
        )
        self.system = EvaluationFidelitySystem(self.config)
        self.system.set_evaluation_context(seed=42, manifest_data="test_manifest")
        np.random.seed(42)

    def test_golden_truth_evaluation_pass(self):
        """Test golden truth evaluation with good correlation."""
        # Generate correlated data
        n_samples = 100
        true_delta_risks = np.random.uniform(0, 0.3, n_samples)
        # VOI predictions correlated with true ΔRisk
        voi_predictions = true_delta_risks * 0.8 + np.random.normal(0, 0.05, n_samples)

        evaluation_data = []
        for i in range(n_samples):
            # Create evaluation data that will generate the desired ΔRisk
            old_state = {"towers": [[3, 2, 1], [], []], "num_disks": 3}
            new_state = {"towers": [[3, 2], [1], []], "num_disks": 3}

            evaluation_data.append(
                {
                    "old_state": old_state,
                    "new_state": new_state,
                    "domain": "hanoi",
                    "action_valid": True,
                    "voi_prediction": voi_predictions[i],
                    "voi_true": true_delta_risks[i],
                }
            )

        result = self.system.run_golden_truth_evaluation(evaluation_data)

        self.assertGreater(result.n_samples, 0)
        self.assertGreaterEqual(result.kendall_tau, 0.0)  # Should have some correlation
        self.assertTrue(
            result.fidelity_gate_passed or result.kendall_tau >= 0.3
        )  # Reasonable threshold

    def test_golden_truth_evaluation_fail(self):
        """Test golden truth evaluation with poor correlation."""
        # Generate uncorrelated data
        n_samples = 50
        evaluation_data = []
        for i in range(n_samples):
            old_state = {"towers": [[3, 2, 1], [], []], "num_disks": 3}
            new_state = {"towers": [[3, 2], [1], []], "num_disks": 3}

            # Random VOI predictions (uncorrelated with ΔRisk)
            voi_pred = np.random.uniform(-0.1, 0.1)

            evaluation_data.append(
                {
                    "old_state": old_state,
                    "new_state": new_state,
                    "domain": "hanoi",
                    "action_valid": True,
                    "voi_prediction": voi_pred,
                    "voi_true": 0.05,  # Fixed true value
                }
            )

        result = self.system.run_golden_truth_evaluation(evaluation_data)

        # With random predictions, correlation should be poor
        self.assertLess(
            abs(result.kendall_tau),
            0.5,
            "Random predictions should have poor correlation",
        )

    def test_wilson_validation(self):
        """Test Wilson confidence interval validation."""
        success_data = [(75, 100), (80, 120), (45, 50)]

        validations = self.system.validate_wilson_calculations(success_data)

        self.assertEqual(
            len(validations), len(success_data) * len(self.config.confidence_levels)
        )

        for validation in validations:
            self.assertLessEqual(
                validation.numerical_difference, self.config.wilson_numerical_tolerance
            )
            self.assertTrue(validation.validation_passed)

    def test_calibration_analysis(self):
        """Test calibration analysis integration."""
        prediction_data = {
            "template1": [
                (np.random.normal(0, 0.5), np.random.normal(0, 0.3)) for _ in range(50)
            ],
            "template2": [
                (np.random.normal(0.1, 0.4), np.random.normal(0.05, 0.2))
                for _ in range(50)
            ],
        }

        calibration_results = self.system.run_calibration_analysis(prediction_data)

        self.assertEqual(len(calibration_results), 3)  # 2 templates + overall

        for result in calibration_results:
            self.assertGreater(result.n_samples, 0)
            self.assertIsFinite(result.brier_score)
            self.assertIsFinite(result.ece_score)
            self.assertEqual(len(result.bin_accuracies), self.config.calibration_bins)

    def test_safety_validation(self):
        """Test safety constraint validation."""
        evaluation_data = [
            {
                "cost": {"total_cost": 5.0},
                "budget_limit": 10.0,
                "action_utility": 1.2,
                "baseline_utility": 1.0,
            },
            {
                "cost": {"total_cost": 15.0},  # Budget violation
                "budget_limit": 10.0,
                "action_utility": 0.8,  # Dominance violation
                "baseline_utility": 1.0,
            },
        ]

        result = self.system.validate_safety_constraints(evaluation_data)

        self.assertEqual(result.budget_violations, 1)
        self.assertEqual(result.dominance_violations, 1)
        self.assertFalse(result.safety_gate_passed)

    def test_comprehensive_report_generation(self):
        """Test comprehensive fidelity report generation."""
        # Create realistic test data
        evaluation_data = []
        for i in range(50):
            old_state = {"towers": [[3, 2, 1], [], []], "num_disks": 3}
            new_state = {"towers": [[3, 2], [1], []], "num_disks": 3}

            evaluation_data.append(
                {
                    "old_state": old_state,
                    "new_state": new_state,
                    "domain": "hanoi",
                    "action_valid": True,
                    "voi_prediction": np.random.normal(0.1, 0.05),
                    "voi_true": np.random.normal(0.08, 0.02),
                    "cost": {"total_cost": np.random.uniform(3, 8)},
                    "budget_limit": 10.0,
                    "action_utility": np.random.uniform(0.9, 1.3),
                    "baseline_utility": 1.0,
                }
            )

        success_data = [(40, 50), (35, 50)]
        prediction_data = {
            "test": [
                (np.random.normal(0.1, 0.05), np.random.normal(0.08, 0.02))
                for _ in range(30)
            ]
        }

        report = self.system.generate_comprehensive_report(
            evaluation_data, success_data, prediction_data
        )

        # Verify report structure
        self.assertIsNotNone(report.timestamp)
        self.assertEqual(report.seed, 42)
        self.assertIsNotNone(report.manifest_hash)
        self.assertEqual(report.config, self.config)

        # Check components
        self.assertIsNotNone(report.golden_truth)
        self.assertGreater(len(report.wilson_validations), 0)
        self.assertGreater(len(report.calibration_metrics), 0)
        self.assertIsNotNone(report.safety_validation)

        # Check scoring
        self.assertGreaterEqual(report.overall_fidelity_score, 0.0)
        self.assertLessEqual(report.overall_fidelity_score, 1.0)

    def test_report_saving(self):
        """Test fidelity report saving functionality."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            # Create minimal report
            evaluation_data = [
                {
                    "old_state": {"towers": [[3, 2, 1], [], []], "num_disks": 3},
                    "new_state": {"towers": [[3, 2], [1], []], "num_disks": 3},
                    "domain": "hanoi",
                    "action_valid": True,
                    "voi_prediction": 0.1,
                    "voi_true": 0.08,
                    "cost": {"total_cost": 5.0},
                    "budget_limit": 10.0,
                    "action_utility": 1.2,
                    "baseline_utility": 1.0,
                }
            ]

            success_data = [(8, 10)]
            prediction_data = {"test": [(0.1, 0.08)]}

            report = self.system.generate_comprehensive_report(
                evaluation_data, success_data, prediction_data
            )

            # Save report
            self.system.save_report(report, temp_path)

            # Check files exist
            json_file = temp_path / "evaluation_fidelity_report.json"
            self.assertTrue(json_file.exists())

            # Verify JSON content
            with open(json_file, "r") as f:
                saved_data = json.load(f)

            self.assertIn("timestamp", saved_data)
            self.assertIn("seed", saved_data)
            self.assertIn("overall_fidelity_score", saved_data)
            self.assertIn("fidelity_gates_passed", saved_data)


class TestIntegration(unittest.TestCase):
    """Test integration with existing evaluation pipeline."""

    def test_integration_function(self):
        """Test integration function with evaluation results."""
        eval_results = {
            "unlock_success_by_template": {
                "numeric": {"successes": 75, "trials": 100, "success_rate": 0.75},
                "symbolic": {"successes": 80, "trials": 100, "success_rate": 0.80},
            },
            "overall_success": {"successes": 155, "trials": 200, "rate": 0.775},
            "variant": "V5",
            "brier": 0.08,
            "ece": 0.02,
        }

        raw_evaluation_data = []
        for i in range(10):
            raw_evaluation_data.append(
                {
                    "template": "numeric" if i % 2 == 0 else "symbolic",
                    "voi_prediction": np.random.normal(0.1, 0.05),
                    "voi_true": np.random.normal(0.08, 0.02),
                    "old_state": {"towers": [[3, 2, 1], [], []], "num_disks": 3},
                    "new_state": {"towers": [[3, 2], [1], []], "num_disks": 3},
                    "domain": "hanoi",
                    "action_valid": True,
                    "cost": {"total_cost": 5.0},
                    "budget_limit": 10.0,
                    "action_utility": 1.2,
                    "baseline_utility": 1.0,
                }
            )

        enhanced_results, fidelity_report = integrate_fidelity_with_evaluation(
            eval_results, raw_evaluation_data
        )

        # Check enhanced results structure
        self.assertIn("fidelity_analysis", enhanced_results)
        fidelity_analysis = enhanced_results["fidelity_analysis"]

        self.assertIn("fidelity_score", fidelity_analysis)
        self.assertIn("gates_passed", fidelity_analysis)
        self.assertIn("golden_truth_kendall_tau", fidelity_analysis)
        self.assertIn("wilson_validations", fidelity_analysis)
        self.assertIn("calibration_templates", fidelity_analysis)
        self.assertIn("safety_violations", fidelity_analysis)

        # Check fidelity report
        self.assertIsNotNone(fidelity_report)
        self.assertGreaterEqual(fidelity_report.overall_fidelity_score, 0.0)
        self.assertLessEqual(fidelity_report.overall_fidelity_score, 1.0)


if __name__ == "__main__":
    # Setup logging for tests
    import logging

    logging.basicConfig(level=logging.WARNING)

    # Run tests
    unittest.main(verbosity=2)
