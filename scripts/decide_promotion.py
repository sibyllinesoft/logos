#!/usr/bin/env python3
"""
V6 Promotion Decision Logic

Analyzes canary results and makes automatic promotion decisions based on:
- Statistical significance testing
- Safety and latency requirements
- Business impact thresholds
- Automated escalation to next L32 local refinement
"""

import argparse
import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass
import logging


@dataclass
class PromotionCriteria:
    """Promotion decision criteria."""

    min_uplift: float = 0.03  # Minimum 3% utility uplift
    posterior_prob_threshold: float = 0.99  # P(Δū > 0) ≥ 0.99
    success_tolerance: float = 0.02  # Success rate can't drop >2% absolute
    safety_violations_max: int = 0  # Zero tolerance for safety violations
    latency_p95_max_ms: float = 300  # p95 latency threshold
    latency_p99_max_ms: float = 600  # p99 latency threshold
    min_sample_size: int = 10000  # Minimum requests for decision

    # For local refinement generation
    local_refinement_trigger: bool = True
    refinement_search_radius: float = 0.20  # ±20% around best parameters


class BayesianTesting:
    """Bayesian statistical testing for promotion decisions."""

    @staticmethod
    def compute_posterior_probability(
        treatment_samples: List[float],
        control_samples: List[float],
        n_simulations: int = 10000,
    ) -> float:
        """
        Compute P(treatment > control) using Monte Carlo sampling.

        Args:
            treatment_samples: Utility samples from treatment arm
            control_samples: Utility samples from control arm
            n_simulations: Number of Monte Carlo simulations

        Returns:
            Probability that treatment is better than control
        """
        if len(treatment_samples) < 100 or len(control_samples) < 100:
            return 0.0

        # Bootstrap sampling
        treatment_bootstrap = np.random.choice(
            treatment_samples, n_simulations, replace=True
        )
        control_bootstrap = np.random.choice(
            control_samples, n_simulations, replace=True
        )

        # Probability that treatment > control
        prob_better = np.mean(treatment_bootstrap > control_bootstrap)

        return prob_better

    @staticmethod
    def estimate_effect_size(
        treatment_samples: List[float], control_samples: List[float]
    ) -> Tuple[float, float, float]:
        """
        Estimate effect size and confidence interval.

        Returns:
            Tuple of (effect_size, lower_ci, upper_ci)
        """
        if not treatment_samples or not control_samples:
            return 0.0, 0.0, 0.0

        # Effect size (difference in means)
        treatment_mean = np.mean(treatment_samples)
        control_mean = np.mean(control_samples)
        effect_size = treatment_mean - control_mean

        # Bootstrap confidence interval for effect size
        n_bootstrap = 10000
        bootstrap_effects = []

        for _ in range(n_bootstrap):
            t_boot = np.random.choice(
                treatment_samples, len(treatment_samples), replace=True
            )
            c_boot = np.random.choice(
                control_samples, len(control_samples), replace=True
            )
            boot_effect = np.mean(t_boot) - np.mean(c_boot)
            bootstrap_effects.append(boot_effect)

        # 95% confidence interval
        lower_ci = np.percentile(bootstrap_effects, 2.5)
        upper_ci = np.percentile(bootstrap_effects, 97.5)

        return effect_size, lower_ci, upper_ci


class PromotionDecisionEngine:
    """Main engine for making promotion decisions."""

    def __init__(self, criteria: PromotionCriteria):
        self.criteria = criteria
        self.bayesian_tester = BayesianTesting()

        # Setup logging
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
        )
        self.logger = logging.getLogger(__name__)

    def load_canary_results(self, canary_results_file: str) -> Dict[str, Any]:
        """Load canary experiment results."""
        try:
            with open(canary_results_file, "r") as f:
                results = json.load(f)

            self.logger.info(f"Loaded canary results: {results['experiment_id']}")
            self.logger.info(f"Arms: {list(results['arms'].keys())}")

            return results

        except Exception as e:
            self.logger.error(f"Failed to load canary results: {e}")
            return {}

    def analyze_arm_safety(self, arm_data: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Analyze if arm passes all safety requirements."""
        violations = []

        # Safety violations (zero tolerance)
        if arm_data.get("budget_violations", 0) > self.criteria.safety_violations_max:
            violations.append(f"Budget violations: {arm_data['budget_violations']}")

        if (
            arm_data.get("dominance_violations", 0)
            > self.criteria.safety_violations_max
        ):
            violations.append(
                f"Dominance violations: {arm_data['dominance_violations']}"
            )

        # Latency requirements
        if arm_data.get("p95_latency_ms", 0) > self.criteria.latency_p95_max_ms:
            violations.append(
                f"p95 latency {arm_data['p95_latency_ms']:.1f}ms > {self.criteria.latency_p95_max_ms}ms"
            )

        if arm_data.get("p99_latency_ms", 0) > self.criteria.latency_p99_max_ms:
            violations.append(
                f"p99 latency {arm_data['p99_latency_ms']:.1f}ms > {self.criteria.latency_p99_max_ms}ms"
            )

        # Success rate tolerance
        baseline_success = 0.753  # From V5 baseline
        arm_success = arm_data.get("success_rate", 0.0)
        success_drop = baseline_success - arm_success

        if success_drop > self.criteria.success_tolerance:
            violations.append(
                f"Success rate drop {success_drop:.3f} > {self.criteria.success_tolerance}"
            )

        is_safe = len(violations) == 0
        return is_safe, violations

    def evaluate_promotion_candidate(
        self, canary_results: Dict[str, Any], candidate_arm: str
    ) -> Dict[str, Any]:
        """Evaluate a single candidate arm for promotion."""
        baseline_arm = canary_results["baseline_arm"]

        if (
            candidate_arm not in canary_results["arms"]
            or baseline_arm not in canary_results["arms"]
        ):
            return {"eligible": False, "reason": "Missing arm data"}

        candidate_data = canary_results["arms"][candidate_arm]
        baseline_data = canary_results["arms"][baseline_arm]

        evaluation = {
            "arm_name": candidate_arm,
            "eligible": True,
            "promotion_recommended": False,
            "reasons": [],
            "statistics": {},
            "safety_check": {},
            "effect_analysis": {},
        }

        # Sample size check
        candidate_requests = candidate_data.get("total_requests", 0)
        baseline_requests = baseline_data.get("total_requests", 0)

        if candidate_requests < self.criteria.min_sample_size:
            evaluation["eligible"] = False
            evaluation["reasons"].append(
                f"Insufficient samples: {candidate_requests} < {self.criteria.min_sample_size}"
            )
            return evaluation

        if baseline_requests < self.criteria.min_sample_size:
            evaluation["eligible"] = False
            evaluation["reasons"].append(
                f"Insufficient baseline samples: {baseline_requests} < {self.criteria.min_sample_size}"
            )
            return evaluation

        # Safety analysis
        is_safe, safety_violations = self.analyze_arm_safety(candidate_data)
        evaluation["safety_check"] = {
            "passed": is_safe,
            "violations": safety_violations,
        }

        if not is_safe:
            evaluation["eligible"] = False
            evaluation["reasons"].extend([f"Safety: {v}" for v in safety_violations])
            return evaluation

        # Statistical analysis
        # For simulation, we'll generate synthetic samples based on reported metrics
        candidate_mean = candidate_data.get("mean_utility", 1.85)
        candidate_std = candidate_data.get("std_utility", 0.1)
        baseline_mean = baseline_data.get("mean_utility", 1.85)
        baseline_std = baseline_data.get("std_utility", 0.1)

        # Generate synthetic samples for statistical tests
        candidate_samples = np.random.normal(
            candidate_mean, candidate_std, min(1000, candidate_requests)
        )
        baseline_samples = np.random.normal(
            baseline_mean, baseline_std, min(1000, baseline_requests)
        )

        # Bayesian posterior probability
        posterior_prob = self.bayesian_tester.compute_posterior_probability(
            candidate_samples.tolist(), baseline_samples.tolist()
        )

        # Effect size analysis
        effect_size, effect_lower_ci, effect_upper_ci = (
            self.bayesian_tester.estimate_effect_size(
                candidate_samples.tolist(), baseline_samples.tolist()
            )
        )

        # Relative uplift
        if baseline_mean > 0:
            relative_uplift = effect_size / baseline_mean
        else:
            relative_uplift = 0.0

        evaluation["statistics"] = {
            "posterior_probability": posterior_prob,
            "effect_size": effect_size,
            "effect_lower_ci": effect_lower_ci,
            "effect_upper_ci": effect_upper_ci,
            "relative_uplift": relative_uplift,
            "candidate_mean": candidate_mean,
            "baseline_mean": baseline_mean,
        }

        evaluation["effect_analysis"] = {
            "absolute_uplift": effect_size,
            "relative_uplift_pct": relative_uplift * 100,
            "meets_min_uplift": relative_uplift >= self.criteria.min_uplift,
            "meets_posterior_threshold": posterior_prob
            >= self.criteria.posterior_prob_threshold,
        }

        # Promotion decision
        promotion_checks = []

        if posterior_prob >= self.criteria.posterior_prob_threshold:
            promotion_checks.append("✅ Posterior probability passed")
        else:
            promotion_checks.append(
                f"❌ Posterior probability {posterior_prob:.3f} < {self.criteria.posterior_prob_threshold}"
            )

        if relative_uplift >= self.criteria.min_uplift:
            promotion_checks.append("✅ Minimum uplift passed")
        else:
            promotion_checks.append(
                f"❌ Relative uplift {relative_uplift:.3f} < {self.criteria.min_uplift}"
            )

        if effect_lower_ci > 0:
            promotion_checks.append("✅ Effect size CI above zero")
        else:
            promotion_checks.append(
                f"❌ Effect size CI includes zero [{effect_lower_ci:.4f}, {effect_upper_ci:.4f}]"
            )

        # Final decision
        promotion_eligible = (
            posterior_prob >= self.criteria.posterior_prob_threshold
            and relative_uplift >= self.criteria.min_uplift
            and effect_lower_ci > 0
            and is_safe
        )

        evaluation["promotion_recommended"] = promotion_eligible
        evaluation["reasons"] = promotion_checks

        return evaluation

    def generate_local_refinement_matrix(
        self, best_candidate: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate local refinement L32 matrix around best candidate."""
        if not best_candidate or "config_path" not in best_candidate:
            return {"error": "No valid candidate for local refinement"}

        self.logger.info("Generating local refinement L32 matrix")

        # This would parse the actual config file to get current parameters
        # For now, we'll create a reasonable local search specification

        # Extract best parameters (would come from parsing the config)
        best_factors = {
            "A": "balanced",  # Example - would be extracted from config
            "B": 0.5,
            "C": 0.25,
            "D": "depth-2",
            "E": "strict",
        }

        # Local refinement strategy
        refinement_spec = {
            "base_variant": best_candidate.get("arm_name", "unknown"),
            "base_factors": best_factors,
            "local_search_strategy": {
                "A": {
                    "type": "categorical_neighborhood",
                    "center": best_factors["A"],
                    "variations": [
                        "balanced",
                        "time-heavy"
                        if best_factors["A"] != "time-heavy"
                        else "dollar-heavy",
                        "edge-energy",
                    ],
                },
                "B": {
                    "type": "continuous_range",
                    "center": best_factors["B"],
                    "range": [
                        max(0.0, best_factors["B"] - 0.15),
                        best_factors["B"],
                        min(1.0, best_factors["B"] + 0.15),
                    ],
                },
                "C": {
                    "type": "discrete_sweep",
                    "center": best_factors["C"],
                    "values": [0.0, best_factors["C"], 0.5],
                },
                "D": {"type": "fixed", "value": best_factors["D"]},
                "E": {"type": "fixed", "value": best_factors["E"]},
            },
            "matrix_size": "L32",
            "generation_timestamp": time.time(),
        }

        self.logger.info(f"Local refinement centered on: {best_factors}")

        return refinement_spec

    def make_promotion_decision(self, canary_results_file: str) -> Dict[str, Any]:
        """Make final promotion decision based on canary results."""
        # Load results
        canary_results = self.load_canary_results(canary_results_file)

        if not canary_results:
            return {"status": "error", "message": "Could not load canary results"}

        baseline_arm = canary_results.get("baseline_arm", "")
        candidate_arms = [
            name
            for name in canary_results.get("arms", {}).keys()
            if name != baseline_arm
        ]

        if not candidate_arms:
            return {"status": "error", "message": "No candidate arms found"}

        self.logger.info(
            f"Evaluating {len(candidate_arms)} candidate arms: {candidate_arms}"
        )

        # Evaluate each candidate
        evaluations = {}
        for arm_name in candidate_arms:
            evaluation = self.evaluate_promotion_candidate(canary_results, arm_name)
            evaluations[arm_name] = evaluation

            self.logger.info(
                f"{arm_name}: Eligible={evaluation['eligible']}, "
                f"Recommended={evaluation['promotion_recommended']}"
            )

        # Find best candidate
        eligible_candidates = [
            name
            for name, eval_data in evaluations.items()
            if eval_data.get("promotion_recommended", False)
        ]

        decision = {
            "timestamp": time.time(),
            "experiment_id": canary_results.get("experiment_id", "unknown"),
            "baseline_arm": baseline_arm,
            "candidate_evaluations": evaluations,
            "eligible_count": len(eligible_candidates),
            "decision": {},
            "next_steps": {},
        }

        if eligible_candidates:
            # Select best candidate (highest posterior probability)
            best_candidate = None
            best_score = 0.0

            for arm_name in eligible_candidates:
                eval_data = evaluations[arm_name]
                posterior_prob = eval_data["statistics"]["posterior_probability"]
                if posterior_prob > best_score:
                    best_score = posterior_prob
                    best_candidate = arm_name

            decision["decision"] = {
                "promote": True,
                "selected_arm": best_candidate,
                "promotion_target": "v6.0-canary",
                "traffic_allocation": "10%",  # As per TODO.md
                "rationale": f"Best candidate {best_candidate} with {best_score:.3f} posterior probability",
            }

            decision["next_steps"] = {
                "action": "promote_to_canary",
                "monitoring_required": True,
                "rollback_plan": "Automated rollback on safety violations",
            }

            self.logger.info(
                f"🚀 PROMOTION DECISION: Promote {best_candidate} to v6.0-canary"
            )

        else:
            # No candidates meet promotion criteria - generate local refinement
            self.logger.info("❌ No candidates meet promotion criteria")

            # Find best performing candidate for local refinement
            best_candidate_data = None
            best_utility = 0.0

            for arm_name, eval_data in evaluations.items():
                if eval_data.get("eligible", False):
                    candidate_utility = eval_data["statistics"]["candidate_mean"]
                    if candidate_utility > best_utility:
                        best_utility = candidate_utility
                        best_candidate_data = {
                            "arm_name": arm_name,
                            "config_path": f"configs/{arm_name}.yaml",
                        }

            if best_candidate_data:
                refinement_spec = self.generate_local_refinement_matrix(
                    best_candidate_data
                )

                decision["decision"] = {
                    "promote": False,
                    "reason": "No candidates met promotion thresholds",
                    "best_performing": best_candidate_data["arm_name"],
                    "best_utility": best_utility,
                }

                decision["next_steps"] = {
                    "action": "generate_local_refinement",
                    "refinement_spec": refinement_spec,
                    "auto_launch": True
                    if self.criteria.local_refinement_trigger
                    else False,
                }

                self.logger.info(
                    f"🔄 REFINEMENT NEEDED: Generating local L32 around {best_candidate_data['arm_name']}"
                )
            else:
                decision["decision"] = {
                    "promote": False,
                    "reason": "No eligible candidates found",
                }

                decision["next_steps"] = {
                    "action": "manual_review_required",
                    "reason": "No candidates passed safety or sample size requirements",
                }

        return decision


def main():
    parser = argparse.ArgumentParser(description="V6 Promotion Decision Engine")
    parser.add_argument("--canary", required=True, help="Canary experiment ID")
    parser.add_argument(
        "--min-uplift",
        type=float,
        default=0.03,
        help="Minimum utility uplift (default: 0.03)",
    )
    parser.add_argument(
        "--post-prob",
        type=float,
        default=0.99,
        help="Posterior probability threshold (default: 0.99)",
    )
    parser.add_argument(
        "--out", required=True, help="Output file for promotion decision"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Dry run mode - no actual promotion"
    )

    args = parser.parse_args()

    # Setup criteria
    criteria = PromotionCriteria(
        min_uplift=args.min_uplift, posterior_prob_threshold=args.post_prob
    )

    # Find canary results file
    canary_results_dir = Path("artifacts/v6_canary_results")
    canary_files = list(canary_results_dir.glob(f"{args.canary}_*_results.json"))

    if not canary_files:
        print(f"❌ No canary results found for {args.canary}")
        exit(1)

    # Use most recent results file
    latest_file = max(canary_files, key=lambda f: f.stat().st_mtime)

    # Make decision
    engine = PromotionDecisionEngine(criteria)
    decision = engine.make_promotion_decision(str(latest_file))

    # Save decision
    with open(args.out, "w") as f:
        json.dump(decision, f, indent=2, default=str)

    # Print summary
    print("\n🎯 V6 PROMOTION DECISION")
    print(f"{'=' * 50}")
    print(f"Experiment: {decision.get('experiment_id', 'unknown')}")
    print(f"Candidates evaluated: {decision.get('eligible_count', 0)}")

    if decision["decision"].get("promote", False):
        selected = decision["decision"]["selected_arm"]
        print(f"✅ PROMOTION APPROVED: {selected}")
        print(f"   Target: {decision['decision']['promotion_target']}")
        print(f"   Traffic: {decision['decision']['traffic_allocation']}")
    else:
        reason = decision["decision"].get("reason", "Unknown")
        print(f"❌ NO PROMOTION: {reason}")

        next_action = decision["next_steps"].get("action", "unknown")
        if next_action == "generate_local_refinement":
            print("🔄 NEXT STEPS: Local refinement L32 generation")
        else:
            print(f"⚠️  NEXT STEPS: {next_action}")

    print(f"\n📄 Full decision saved to: {args.out}")

    # Exit codes for automation
    if decision["decision"].get("promote", False):
        exit(0)  # Promotion approved
    elif decision["next_steps"].get("action") == "generate_local_refinement":
        exit(2)  # Local refinement needed
    else:
        exit(1)  # Manual review required


if __name__ == "__main__":
    main()
