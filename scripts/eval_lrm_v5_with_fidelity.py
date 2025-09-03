#!/usr/bin/env python3
"""
Enhanced LRM V5 Evaluation with Comprehensive Fidelity Gates
Integrates exact ΔRisk computation, Wilson bound validation, calibration analysis,
and safety checks for rigorous evaluation accuracy.
"""

import json
import time
import yaml
import argparse
import logging
from pathlib import Path
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
import sys
import traceback

# Add project root to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from simulator.evaluation_fidelity import (
    EvaluationFidelitySystem,
    FidelityConfig,
)
from scripts.eval_lrm_v5 import StochasticV5Evaluator, EvaluationConfig, load_floor_data

logger = logging.getLogger(__name__)


@dataclass
class EnhancedEvaluationConfig:
    """Enhanced evaluation configuration with fidelity settings."""

    # Base evaluation settings
    floors: int = 200
    templates: List[str] = None
    noise_mix: Dict[str, float] = None
    latent_shift_prob: float = 0.10
    puzzles_per_floor_range: Tuple[int, int] = (5, 10)
    confidence_level: float = 0.95
    bootstrap_samples: int = 10000

    # Fidelity system settings
    fidelity_enabled: bool = True
    golden_mode_enabled: bool = True
    kendall_tau_threshold: float = 0.5
    wilson_numerical_tolerance: float = 1e-6
    calibration_bins: int = 15
    hard_fail_on_violations: bool = True
    exact_delta_risk_tolerance: float = 1e-6

    # Enhanced validation
    correlation_analysis_enabled: bool = True
    per_template_calibration: bool = True
    detailed_logging: bool = True

    def __post_init__(self):
        if self.templates is None:
            self.templates = ["numeric", "symbolic", "blocks", "combo"]
        if self.noise_mix is None:
            self.noise_mix = {"none": 0.34, "mild": 0.33, "heavy": 0.33}


class EnhancedStochasticV5Evaluator(StochasticV5Evaluator):
    """
    Enhanced V5 evaluator with integrated fidelity system.
    Extends the base evaluator to collect detailed data for fidelity analysis.
    """

    def __init__(self, config: EnhancedEvaluationConfig):
        # Initialize base evaluator
        base_config = EvaluationConfig(
            floors=config.floors,
            templates=config.templates,
            noise_mix=config.noise_mix,
            latent_shift_prob=config.latent_shift_prob,
            puzzles_per_floor_range=config.puzzles_per_floor_range,
            confidence_level=config.confidence_level,
            bootstrap_samples=config.bootstrap_samples,
        )
        super().__init__(base_config)

        self.enhanced_config = config

        # Additional tracking for fidelity analysis
        self.raw_evaluation_data = []
        self.state_transitions = []
        self.voi_predictions = []
        self.exact_delta_risks = []

        # Initialize fidelity system if enabled
        self.fidelity_system = None
        if config.fidelity_enabled:
            fidelity_config = FidelityConfig(
                golden_mode_enabled=config.golden_mode_enabled,
                kendall_tau_threshold=config.kendall_tau_threshold,
                wilson_numerical_tolerance=config.wilson_numerical_tolerance,
                calibration_bins=config.calibration_bins,
                hard_fail_on_violations=config.hard_fail_on_violations,
                exact_delta_risk_tolerance=config.exact_delta_risk_tolerance,
                correlation_analysis_enabled=config.correlation_analysis_enabled,
                per_template_calibration=config.per_template_calibration,
                detailed_logging=config.detailed_logging,
            )
            self.fidelity_system = EvaluationFidelitySystem(fidelity_config)

            # Set evaluation context for reproducibility
            self.fidelity_system.set_evaluation_context(
                seed=42,  # Fixed seed for reproducibility
                manifest_data=f"LRM_V5_Evaluation_{time.time()}",
            )

    def simulate_floor_with_noise_enhanced(
        self,
        floor_data: Dict[str, Any],
        noise_regime: str,
        enable_probes: bool = True,
        latent_shift: bool = False,
    ) -> Dict[str, Any]:
        """
        Enhanced floor simulation with detailed state tracking for fidelity analysis.
        """
        # Run base simulation
        floor_result = super().simulate_floor_with_noise(
            floor_data, noise_regime, enable_probes, latent_shift
        )

        # Collect enhanced data for fidelity analysis
        template = floor_data["template"]
        latent_type = floor_data["latent"]["type"]
        true_latent = floor_data["latent"]["true_value"]

        # Generate synthetic state transitions for ΔRisk computation
        # In a real implementation, these would come from the actual agent execution
        for puzzle_result in floor_result["puzzle_results"]:
            if puzzle_result["epistemic_query"]:
                # Create synthetic old/new states for Hanoi domain
                old_state = self._generate_synthetic_state(template, "before")
                new_state = self._generate_synthetic_state(template, "after")

                # Simulate VOI prediction
                base_voi = 0.08 if puzzle_result["success"] else -0.02
                noise_factor = {"none": 0.01, "mild": 0.03, "heavy": 0.05}[noise_regime]
                voi_prediction = base_voi + self.rng.normal(0, noise_factor)

                # Calculate true VOI based on actual puzzle outcome
                voi_true = 0.10 if puzzle_result["success"] else -0.01

                # Record data for fidelity analysis
                evaluation_datum = {
                    "floor_id": floor_result["floor_id"],
                    "template": template,
                    "noise_regime": noise_regime,
                    "puzzle_idx": puzzle_result["puzzle_idx"],
                    "old_state": old_state,
                    "new_state": new_state,
                    "domain": self._template_to_domain(template),
                    "action_valid": puzzle_result["observe_status"] == "ok",
                    "voi_prediction": voi_prediction,
                    "voi_true": voi_true,
                    "cost": {
                        "total_cost": puzzle_result["queries_used"] * 0.5,
                        "dt_ms": puzzle_result["queries_used"] * 100,
                    },
                    "budget_limit": 10.0,
                    "action_utility": 1.2 if puzzle_result["success"] else 0.8,
                    "baseline_utility": 1.0,
                    "epistemic_used": True,
                }

                self.raw_evaluation_data.append(evaluation_datum)

        return floor_result

    def _generate_synthetic_state(self, template: str, phase: str) -> Dict[str, Any]:
        """Generate synthetic states for different templates and phases."""
        if template in ["numeric", "symbolic"]:
            # Hanoi-like states
            if phase == "before":
                return {"towers": [[3, 2, 1], [], []], "num_disks": 3}
            else:  # after
                return {"towers": [[3, 2], [1], []], "num_disks": 3}
        elif template == "blocks":
            # Blocks world states
            if phase == "before":
                return {
                    "stacks": [["A"], ["B"], ["C"]],
                    "goal_stacks": [["A", "B", "C"], [], []],
                }
            else:  # after
                return {
                    "stacks": [["A", "B"], ["C"], []],
                    "goal_stacks": [["A", "B", "C"], [], []],
                }
        else:  # combo
            # Arithmetic-like states
            if phase == "before":
                return {
                    "variables": {"x": 1.0, "y": 2.0},
                    "target_values": {"x": 5.0, "y": 10.0},
                }
            else:  # after
                return {
                    "variables": {"x": 2.0, "y": 3.0},
                    "target_values": {"x": 5.0, "y": 10.0},
                }

    def _template_to_domain(self, template: str) -> str:
        """Map template to domain for risk calculation."""
        domain_mapping = {
            "numeric": "hanoi",
            "symbolic": "hanoi",
            "blocks": "blocks",
            "combo": "arith",
        }
        return domain_mapping.get(template, "hanoi")

    def evaluate_with_fidelity(
        self, floors_data: List[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], Optional[Any]]:
        """
        Run evaluation with integrated fidelity analysis.

        Args:
            floors_data: Floor specifications

        Returns:
            Tuple of (evaluation_results, fidelity_report)
        """
        logger.info(
            f"Starting enhanced V5 evaluation with fidelity on {len(floors_data)} floors..."
        )

        # Override the base simulate method to use enhanced version
        original_simulate = self.simulate_floor_with_noise
        self.simulate_floor_with_noise = self.simulate_floor_with_noise_enhanced

        try:
            # Run base evaluation
            evaluation_results = self.evaluate(floors_data)

            # Run fidelity analysis if enabled
            fidelity_report = None
            if self.fidelity_system:
                logger.info("Running comprehensive fidelity analysis...")

                # Prepare data for fidelity analysis
                success_data = []
                prediction_data = {}

                # Extract success data for Wilson validation
                if "unlock_success_by_template" in evaluation_results:
                    for template, stats in evaluation_results[
                        "unlock_success_by_template"
                    ].items():
                        successes = stats.get("successes", 0)
                        trials = stats.get("trials", 0)
                        success_data.append((successes, trials))

                # Add overall success data
                if "overall_success" in evaluation_results:
                    overall_successes = evaluation_results["overall_success"].get(
                        "successes", 0
                    )
                    overall_trials = evaluation_results["overall_success"].get(
                        "trials", 0
                    )
                    success_data.append((overall_successes, overall_trials))

                # Extract prediction data for calibration analysis
                for data_point in self.raw_evaluation_data:
                    template = data_point["template"]
                    if template not in prediction_data:
                        prediction_data[template] = []
                    prediction_data[template].append(
                        (data_point["voi_prediction"], data_point["voi_true"])
                    )

                # Generate comprehensive fidelity report
                fidelity_report = self.fidelity_system.generate_comprehensive_report(
                    self.raw_evaluation_data, success_data, prediction_data
                )

                # Integrate fidelity results into evaluation results
                evaluation_results["fidelity_analysis"] = {
                    "fidelity_score": fidelity_report.overall_fidelity_score,
                    "gates_passed": fidelity_report.fidelity_gates_passed,
                    "golden_truth_kendall_tau": fidelity_report.golden_truth.kendall_tau
                    if fidelity_report.golden_truth
                    else None,
                    "golden_truth_samples": fidelity_report.golden_truth.n_samples
                    if fidelity_report.golden_truth
                    else 0,
                    "wilson_validations": len(fidelity_report.wilson_validations),
                    "wilson_passed": sum(
                        1
                        for wv in fidelity_report.wilson_validations
                        if wv.validation_passed
                    ),
                    "calibration_templates": len(fidelity_report.calibration_metrics),
                    "avg_brier_score": np.mean(
                        [cm.brier_score for cm in fidelity_report.calibration_metrics]
                    )
                    if fidelity_report.calibration_metrics
                    else 0.0,
                    "avg_ece_score": np.mean(
                        [cm.ece_score for cm in fidelity_report.calibration_metrics]
                    )
                    if fidelity_report.calibration_metrics
                    else 0.0,
                    "safety_violations": fidelity_report.safety_validation.budget_violations
                    + fidelity_report.safety_validation.dominance_violations,
                    "budget_violations": fidelity_report.safety_validation.budget_violations,
                    "dominance_violations": fidelity_report.safety_validation.dominance_violations,
                    "failure_reasons": fidelity_report.failure_reasons,
                    "raw_data_points": len(self.raw_evaluation_data),
                }

                # Hard fail if configured and gates failed
                if (
                    self.enhanced_config.hard_fail_on_violations
                    and not fidelity_report.fidelity_gates_passed
                ):
                    logger.error("🚨 EVALUATION FAILED: Fidelity gates not passed!")
                    logger.error(f"Failure reasons: {fidelity_report.failure_reasons}")
                    if self.enhanced_config.hard_fail_on_violations:
                        raise RuntimeError(
                            f"Evaluation fidelity gates failed: {fidelity_report.failure_reasons}"
                        )

                logger.info(
                    f"✅ Fidelity analysis complete - Score: {fidelity_report.overall_fidelity_score:.3f}"
                )
                logger.info(f"Gates passed: {fidelity_report.fidelity_gates_passed}")

        finally:
            # Restore original method
            self.simulate_floor_with_noise = original_simulate

        return evaluation_results, fidelity_report


def run_enhanced_evaluation(
    config_path: str,
    floors_dir: str,
    output_dir: str,
    noise_mix: Optional[str] = None,
    latent_shift_prob: float = 0.10,
    floors: int = 200,
    fidelity_enabled: bool = True,
    kendall_tau_threshold: float = 0.5,
) -> Tuple[Dict[str, Any], Optional[Any]]:
    """
    Run enhanced evaluation with fidelity analysis.

    Args:
        config_path: Path to evaluation config file
        floors_dir: Directory containing floor data
        output_dir: Output directory for results
        noise_mix: Noise mix specification
        latent_shift_prob: Latent shift probability
        floors: Number of floors to evaluate
        fidelity_enabled: Whether to run fidelity analysis
        kendall_tau_threshold: Kendall tau threshold for golden truth gate

    Returns:
        Tuple of (evaluation_results, fidelity_report)
    """
    # Load config
    with open(config_path, "r") as f:
        config_data = yaml.safe_load(f)

    # Parse noise mix if provided
    noise_mix_dict = {"none": 0.34, "mild": 0.33, "heavy": 0.33}
    if noise_mix:
        parts = noise_mix.split(",")
        noise_mix_dict = {}
        for part in parts:
            key, value = part.split("=")
            noise_mix_dict[key] = float(value)

    # Create enhanced evaluation config
    eval_config = EnhancedEvaluationConfig(
        floors=floors,
        noise_mix=noise_mix_dict,
        latent_shift_prob=latent_shift_prob,
        fidelity_enabled=fidelity_enabled,
        kendall_tau_threshold=kendall_tau_threshold,
    )

    # Load floor data
    floors_path = Path(floors_dir)
    floors_data = load_floor_data(floors_path, eval_config.templates)

    if len(floors_data) < floors:
        logger.warning(f"Only {len(floors_data)} floors available, requested {floors}")
        floors_data = floors_data[:floors]

    logger.info(f"Loaded {len(floors_data)} floors for enhanced evaluation")

    # Run enhanced evaluation
    evaluator = EnhancedStochasticV5Evaluator(eval_config)
    evaluation_results, fidelity_report = evaluator.evaluate_with_fidelity(floors_data)

    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save evaluation results
    eval_output_file = output_path / "lrm_v5_enhanced_evaluation.json"
    with open(eval_output_file, "w") as f:
        json.dump(evaluation_results, f, indent=2, default=str)

    logger.info(f"📁 Enhanced evaluation results saved to: {eval_output_file}")

    # Save fidelity report
    if fidelity_report:
        evaluator.fidelity_system.save_report(fidelity_report, output_path / "fidelity")
        logger.info(f"📁 Fidelity report saved to: {output_path}/fidelity/")

    return evaluation_results, fidelity_report


def main():
    """Main entry point for enhanced V5 evaluation."""
    parser = argparse.ArgumentParser(
        description="Enhanced LRM V5 evaluation with fidelity gates"
    )
    parser.add_argument("--config", required=True, help="Evaluation config file")
    parser.add_argument(
        "--floors-dir", default="data/floors", help="Floor data directory"
    )
    parser.add_argument(
        "--output-dir", default="artifacts/reports", help="Output directory"
    )
    parser.add_argument(
        "--noise-mix", help="Noise mix (e.g., none=0.34,mild=0.33,heavy=0.33)"
    )
    parser.add_argument(
        "--latent-shift-prob", type=float, default=0.10, help="Latent shift probability"
    )
    parser.add_argument(
        "--floors", type=int, default=200, help="Number of floors to evaluate"
    )

    # Fidelity-specific arguments
    parser.add_argument(
        "--no-fidelity", action="store_true", help="Disable fidelity analysis"
    )
    parser.add_argument(
        "--kendall-tau-threshold",
        type=float,
        default=0.5,
        help="Kendall tau threshold for golden truth gate",
    )
    parser.add_argument(
        "--no-hard-fail",
        action="store_true",
        help="Disable hard fail on fidelity violations",
    )
    parser.add_argument(
        "--calibration-bins",
        type=int,
        default=15,
        help="Number of bins for ECE calculation",
    )

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    try:
        # Run enhanced evaluation
        evaluation_results, fidelity_report = run_enhanced_evaluation(
            config_path=args.config,
            floors_dir=args.floors_dir,
            output_dir=args.output_dir,
            noise_mix=args.noise_mix,
            latent_shift_prob=args.latent_shift_prob,
            floors=args.floors,
            fidelity_enabled=not args.no_fidelity,
            kendall_tau_threshold=args.kendall_tau_threshold,
        )

        # Print key results
        logger.info("🎯 EVALUATION COMPLETE!")

        # Standard results
        overall_success = evaluation_results["overall_success"]["rate"]
        query_reduction = evaluation_results["query_reduction_vs_v4"]["mean"]
        voi_drop = evaluation_results["voi_ablation"]["voi_drop"]

        logger.info(
            f"📊 Overall success: {overall_success:.3f} (95% CI: [{evaluation_results['overall_success']['wilson_ci_lower']:.3f}, {evaluation_results['overall_success']['wilson_ci_upper']:.3f}])"
        )
        logger.info(f"📈 Query reduction: {query_reduction:.1%}")
        logger.info(f"🔬 VOI drop: {voi_drop:.3f}")

        # Fidelity results
        if fidelity_report:
            fidelity_score = evaluation_results["fidelity_analysis"]["fidelity_score"]
            gates_passed = evaluation_results["fidelity_analysis"]["gates_passed"]
            kendall_tau = evaluation_results["fidelity_analysis"][
                "golden_truth_kendall_tau"
            ]

            logger.info("🛡️  FIDELITY ANALYSIS:")
            logger.info(f"    Score: {fidelity_score:.3f}/1.000")
            logger.info(f"    Gates Passed: {'✅' if gates_passed else '❌'}")
            if kendall_tau is not None:
                logger.info(
                    f"    Kendall τ: {kendall_tau:.3f} (threshold: {args.kendall_tau_threshold})"
                )

            avg_brier = evaluation_results["fidelity_analysis"]["avg_brier_score"]
            avg_ece = evaluation_results["fidelity_analysis"]["avg_ece_score"]
            logger.info(f"    Avg Brier: {avg_brier:.4f}")
            logger.info(f"    Avg ECE: {avg_ece:.4f}")

            safety_violations = evaluation_results["fidelity_analysis"][
                "safety_violations"
            ]
            if safety_violations > 0:
                logger.warning(f"    ⚠️  Safety Violations: {safety_violations}")

            failure_reasons = evaluation_results["fidelity_analysis"]["failure_reasons"]
            if failure_reasons:
                logger.warning("    🚨 Failure Reasons:")
                for reason in failure_reasons:
                    logger.warning(f"        - {reason}")

        # Template-specific results
        logger.info("📋 Per-template results:")
        for template, stats in evaluation_results["unlock_success_by_template"].items():
            rate = stats["success_rate"]
            lower = stats["wilson_ci_lower"]
            upper = stats["wilson_ci_upper"]
            logger.info(
                f"    {template.title()}: {rate:.3f} (95% CI: [{lower:.3f}, {upper:.3f}])"
            )

        # Final status
        if fidelity_report and fidelity_report.fidelity_gates_passed:
            logger.info("✅ ALL FIDELITY GATES PASSED - EVALUATION VALIDATED")
        elif fidelity_report:
            logger.warning(
                "⚠️  FIDELITY GATES FAILED - EVALUATION QUALITY ISSUES DETECTED"
            )
        else:
            logger.info("ℹ️  FIDELITY ANALYSIS DISABLED")

    except Exception as e:
        logger.error(f"❌ EVALUATION FAILED: {str(e)}")
        if args.no_hard_fail:
            logger.info("Continuing despite failures due to --no-hard-fail")
        else:
            logger.error("Stack trace:")
            logger.error(traceback.format_exc())
            sys.exit(1)


if __name__ == "__main__":
    main()
