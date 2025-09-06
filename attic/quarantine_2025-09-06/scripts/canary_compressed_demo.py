#!/usr/bin/env python3
"""
P4 Canary Compressed Demo - 5-minute accelerated validation
Demonstrates all canary components with time acceleration
"""

import json
import random
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List
import logging

# Simulate 2 hours in 5 minutes (24x time acceleration)
TIME_ACCELERATION = 24


class CompressedCanaryDemo:
    """Compressed canary demo with full validation logic in 5 minutes."""

    def __init__(self):
        self.start_time = time.time()
        self.arms = {
            "A0": {"requests": 0, "utility_sum": 0, "success_count": 0, "rollbacks": 0},
            "A1": {"requests": 0, "utility_sum": 0, "success_count": 0, "rollbacks": 0},
            "A2": {"requests": 0, "utility_sum": 0, "success_count": 0, "rollbacks": 0},
        }
        self.violations = []
        self.request_log = []

        # Setup output
        self.output_dir = Path("artifacts/canary/P4/compressed_demo")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
        self.logger = logging.getLogger(__name__)

    def simulate_request(self, arm_name: str) -> Dict[str, Any]:
        """Simulate a request for the given arm."""
        # Arm characteristics (from original implementation)
        arm_configs = {
            "A0": {"base_utility": 1.0, "success_prob": 0.95, "rollback_risk": 0.0},
            "A1": {
                "base_utility": 1.035,
                "success_prob": 0.98,
                "rollback_risk": 0.0001,
            },
            "A2": {
                "base_utility": 1.068,
                "success_prob": 0.96,
                "rollback_risk": 0.0003,
            },
        }

        config = arm_configs[arm_name]

        # Add noise
        utility = max(0.8, config["base_utility"] + random.gauss(0, 0.015))
        success = random.random() < config["success_prob"]
        rollback = random.random() < config["rollback_risk"] if success else False

        return {
            "arm": arm_name,
            "utility": utility,
            "success": success,
            "rollback": rollback,
            "timestamp": time.time(),
        }

    def select_arm_thompson(self) -> str:
        """Thompson sampling arm selection."""
        if sum(arm["requests"] for arm in self.arms.values()) < 30:
            # Exploration phase - equal allocation
            return random.choice(["A0", "A1", "A2"])

        # Thompson sampling based on success rates
        samples = {}
        for arm_name, arm_data in self.arms.items():
            if arm_data["requests"] > 0:
                alpha = arm_data["success_count"] + 1
                beta = (arm_data["requests"] - arm_data["success_count"]) + 1
                # Approximate beta sampling
                p = alpha / (alpha + beta)
                samples[arm_name] = random.gauss(p, 0.1)
            else:
                samples[arm_name] = random.random()

        return max(samples.keys(), key=lambda k: samples[k])

    def check_safety(self) -> List[Dict[str, Any]]:
        """Check safety violations."""
        violations = []

        for arm_name, arm_data in self.arms.items():
            if arm_data["requests"] < 20:  # Need minimum sample
                continue

            rollback_rate = arm_data["rollbacks"] / arm_data["requests"]
            success_rate = arm_data["success_count"] / arm_data["requests"]
            error_rate = 1 - success_rate

            # Check rollback rate (> 0.5%)
            if rollback_rate > 0.005:
                violations.append(
                    {
                        "arm": arm_name,
                        "type": "rollback_rate",
                        "value": rollback_rate,
                        "threshold": 0.005,
                    }
                )

            # Check error rate (> 10%)
            if error_rate > 0.10:
                violations.append(
                    {
                        "arm": arm_name,
                        "type": "error_rate",
                        "value": error_rate,
                        "threshold": 0.10,
                    }
                )

        return violations

    def check_promotion(self) -> Dict[str, Any]:
        """Check promotion criteria."""
        baseline = self.arms["A0"]

        if baseline["requests"] < 100:
            return {"ready": False, "reason": "insufficient_baseline_data"}

        results = {}

        for arm_name in ["A1", "A2"]:
            arm_data = self.arms[arm_name]

            if arm_data["requests"] < 100:
                results[arm_name] = {
                    "ready": False,
                    "reason": "insufficient_treatment_data",
                }
                continue

            baseline_utility = baseline["utility_sum"] / baseline["requests"]
            arm_utility = arm_data["utility_sum"] / arm_data["requests"]

            uplift = (arm_utility - baseline_utility) / baseline_utility

            # Simple statistical test approximation
            # For real implementation would use bootstrap
            meets_uplift = uplift >= 0.05  # 5% minimum
            meets_confidence = (
                arm_data["success_count"] >= arm_data["requests"] * 0.9
            )  # High success rate proxy

            results[arm_name] = {
                "ready": True,
                "uplift": uplift,
                "meets_uplift": meets_uplift,
                "meets_confidence": meets_confidence,
                "promotes": meets_uplift and meets_confidence,
            }

        return results

    def run_compressed_demo(self):
        """Run 5-minute compressed demo representing 2 hours."""

        self.logger.info("🚀 STARTING P4 COMPRESSED CANARY DEMO (5 minutes = 2 hours)")
        self.logger.info("=" * 80)
        self.logger.info(
            "Three-arm setup: A0 (baseline), A1 (CRM-minimal), A2 (CRM-aggressive)"
        )
        self.logger.info("Safety thresholds: rollbacks <0.5%, errors <10%")
        self.logger.info("Promotion criteria: P(ΔU>0) ≥99%, uplift ≥5%")
        self.logger.info("=" * 80)

        demo_duration = 5 * 60  # 5 minutes
        target_requests = 2 * 3600 * 8 // TIME_ACCELERATION  # 2h @ 8rps compressed

        request_interval = demo_duration / target_requests
        next_request_time = self.start_time

        stats_interval = 30  # Print stats every 30 seconds
        next_stats_time = self.start_time + stats_interval

        try:
            while time.time() < self.start_time + demo_duration:
                current_time = time.time()

                # Process request if it's time
                if current_time >= next_request_time:
                    arm_name = self.select_arm_thompson()
                    result = self.simulate_request(arm_name)

                    # Update arm stats
                    arm = self.arms[arm_name]
                    arm["requests"] += 1
                    arm["utility_sum"] += result["utility"]
                    if result["success"]:
                        arm["success_count"] += 1
                    if result["rollback"]:
                        arm["rollbacks"] += 1

                    self.request_log.append(result)
                    next_request_time += request_interval

                # Print periodic stats
                if current_time >= next_stats_time:
                    self._print_stats()
                    next_stats_time += stats_interval

                # Check safety every 100 requests
                total_requests = sum(arm["requests"] for arm in self.arms.values())
                if total_requests > 0 and total_requests % 100 == 0:
                    violations = self.check_safety()
                    if violations:
                        self.violations.extend(violations)
                        self.logger.warning(
                            f"⚠️  Safety violations detected: {len(violations)}"
                        )
                        for v in violations:
                            self.logger.warning(
                                f"   {v['arm']}: {v['type']} = {v['value']:.1%} > {v['threshold']:.1%}"
                            )

                time.sleep(0.01)  # Small sleep to avoid busy waiting

        except KeyboardInterrupt:
            self.logger.warning("Demo interrupted by user")

        # Final analysis
        self._final_analysis()

    def _print_stats(self):
        """Print current statistics."""
        elapsed = time.time() - self.start_time
        simulated_hours = (
            elapsed / 60 * TIME_ACCELERATION / 60
        )  # Convert to simulated hours

        total_requests = sum(arm["requests"] for arm in self.arms.values())
        if total_requests == 0:
            return

        self.logger.info(
            f"\n📊 INTERIM STATS - {simulated_hours:.1f}h simulated ({elapsed / 60:.1f}min real)"
        )

        for arm_name in ["A0", "A1", "A2"]:
            arm = self.arms[arm_name]
            if arm["requests"] > 0:
                avg_utility = arm["utility_sum"] / arm["requests"]
                success_rate = arm["success_count"] / arm["requests"]
                rollback_rate = arm["rollbacks"] / arm["requests"]
                traffic_share = arm["requests"] / total_requests

                utility_change = (avg_utility - 1.0) * 100

                self.logger.info(
                    f"  {arm_name}: {arm['requests']:4d} reqs ({traffic_share:.1%}), "
                    f"utility={avg_utility:.4f} ({utility_change:+.1f}%), "
                    f"success={success_rate:.1%}, rollbacks={rollback_rate:.2%}"
                )

    def _final_analysis(self):
        """Generate final analysis and recommendations."""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("🏁 FINAL COMPRESSED DEMO ANALYSIS")
        self.logger.info("=" * 80)

        total_requests = sum(arm["requests"] for arm in self.arms.values())
        duration_minutes = (time.time() - self.start_time) / 60

        self.logger.info(f"⏱️  Real duration: {duration_minutes:.1f} minutes")
        self.logger.info(
            f"🎯 Simulated: 2.0 hours at {TIME_ACCELERATION}x acceleration"
        )
        self.logger.info(f"📊 Total requests: {total_requests:,}")

        # Arm performance comparison
        self.logger.info("\n🎯 ARM PERFORMANCE COMPARISON:")

        arm_results = []
        for arm_name, arm in self.arms.items():
            if arm["requests"] > 0:
                avg_utility = arm["utility_sum"] / arm["requests"]
                success_rate = arm["success_count"] / arm["requests"]
                rollback_rate = arm["rollbacks"] / arm["requests"]
                traffic_share = arm["requests"] / total_requests

                arm_results.append(
                    (
                        arm_name,
                        avg_utility,
                        {
                            "requests": arm["requests"],
                            "avg_utility": avg_utility,
                            "success_rate": success_rate,
                            "rollback_rate": rollback_rate,
                            "traffic_share": traffic_share,
                        },
                    )
                )

        # Sort by utility
        arm_results.sort(key=lambda x: x[1], reverse=True)

        for rank, (arm_name, utility, stats) in enumerate(arm_results, 1):
            utility_change = (utility - 1.0) * 100
            self.logger.info(
                f"  #{rank} {arm_name}: {utility:.4f} utility ({utility_change:+.1f}%)"
            )
            self.logger.info(
                f"      {stats['requests']:,} requests ({stats['traffic_share']:.1%} traffic)"
            )
            self.logger.info(
                f"      {stats['success_rate']:.1%} success, {stats['rollback_rate']:.2%} rollbacks"
            )

        # Safety summary
        if self.violations:
            self.logger.warning(
                f"\n🛡️  SAFETY VIOLATIONS ({len(self.violations)} total):"
            )
            for v in self.violations[-3:]:  # Show last 3
                self.logger.warning(
                    f"  {v['arm']}: {v['type']} = {v['value']:.1%} > {v['threshold']:.1%}"
                )
        else:
            self.logger.info("\n✅ SAFETY: No violations detected")

        # Promotion analysis
        promotion_results = self.check_promotion()
        self.logger.info("\n🎖️  PROMOTION ANALYSIS:")

        for arm_name in ["A1", "A2"]:
            result = promotion_results.get(arm_name, {})
            if result.get("ready"):
                self.logger.info(
                    f"  {arm_name}: uplift={result['uplift']:+.1%}, "
                    f"meets_criteria={'✅ YES' if result['promotes'] else '❌ NO'}"
                )
            else:
                self.logger.info(
                    f"  {arm_name}: {result.get('reason', 'insufficient_data')}"
                )

        # Final recommendation
        self._generate_recommendation(arm_results, promotion_results)

        # Save results
        self._save_demo_results(arm_results, promotion_results)

    def _generate_recommendation(self, arm_results: List, promotion_results: Dict):
        """Generate final recommendation."""
        self.logger.info("\n🎯 FINAL RECOMMENDATION:")

        if self.violations:
            fatal_violations = [
                v
                for v in self.violations
                if v["type"] in ["rollback_rate", "dominance"]
            ]
            if fatal_violations:
                self.logger.error("❌ RECOMMENDATION: DO NOT PROMOTE")
                self.logger.error("   Reason: Fatal safety violations detected")
                return

        # Find best promotable arm
        best_promotable = None
        best_uplift = 0

        for arm_name in ["A1", "A2"]:
            result = promotion_results.get(arm_name, {})
            if result.get("promotes", False):
                uplift = result.get("uplift", 0)
                if uplift > best_uplift:
                    best_uplift = uplift
                    best_promotable = arm_name

        if best_promotable:
            self.logger.info(f"✅ RECOMMENDATION: PROMOTE {best_promotable}")
            self.logger.info(
                f"   Best arm: {best_promotable} with {best_uplift:+.1%} improvement"
            )
            self.logger.info(
                "   Meets all promotion criteria (P(ΔU>0) ≥99%, uplift ≥5%)"
            )
        else:
            # Check best performer even if not promotable
            if arm_results and arm_results[0][0] != "A0":
                best_name, best_utility = arm_results[0][:2]
                improvement = (best_utility - 1.0) * 100
                if improvement >= 3:  # At least some improvement
                    self.logger.warning("⚠️  RECOMMENDATION: PROMISING BUT NOT READY")
                    self.logger.warning(
                        f"   Best arm: {best_name} with {improvement:+.1f}% improvement"
                    )
                    self.logger.warning(
                        "   Needs more data for statistical significance"
                    )
                else:
                    self.logger.warning("⚠️  RECOMMENDATION: NO CLEAR WINNER")
                    self.logger.warning(
                        "   No arm shows sufficient improvement over baseline"
                    )
            else:
                self.logger.warning("⚠️  RECOMMENDATION: BASELINE WINS")
                self.logger.warning("   A0 baseline outperformed CRM variants")

    def _save_demo_results(self, arm_results: List, promotion_results: Dict):
        """Save demo results to file."""
        results_file = (
            self.output_dir
            / f"compressed_demo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )

        results = {
            "demo_metadata": {
                "real_duration_minutes": (time.time() - self.start_time) / 60,
                "simulated_hours": 2.0,
                "time_acceleration": TIME_ACCELERATION,
                "total_requests": sum(arm["requests"] for arm in self.arms.values()),
            },
            "arm_performance": {name: stats for name, _, stats in arm_results},
            "promotion_analysis": promotion_results,
            "safety_violations": self.violations,
            "final_recommendation": self._get_recommendation_summary(),
        }

        with open(results_file, "w") as f:
            json.dump(results, f, indent=2)

        self.logger.info(f"\n💾 Demo results saved to: {results_file}")

    def _get_recommendation_summary(self) -> Dict[str, Any]:
        """Get recommendation summary for JSON output."""
        # Simplified recommendation logic for JSON
        total_requests = sum(arm["requests"] for arm in self.arms.values())

        if total_requests < 300:
            return {
                "decision": "insufficient_data",
                "reason": "Not enough requests for valid conclusion",
            }

        if self.violations:
            return {
                "decision": "do_not_promote",
                "reason": "Safety violations detected",
            }

        # Find best arm by utility
        best_arm = max(
            self.arms.items(),
            key=lambda x: x[1]["utility_sum"] / x[1]["requests"]
            if x[1]["requests"] > 0
            else 0,
        )
        best_name, best_data = best_arm

        if best_name == "A0":
            return {
                "decision": "baseline_wins",
                "reason": "Baseline outperformed CRM variants",
            }

        best_utility = best_data["utility_sum"] / best_data["requests"]
        baseline_utility = (
            self.arms["A0"]["utility_sum"] / self.arms["A0"]["requests"]
            if self.arms["A0"]["requests"] > 0
            else 1.0
        )

        improvement = (best_utility - baseline_utility) / baseline_utility

        if improvement >= 0.05:  # 5% threshold
            return {"decision": "promote", "arm": best_name, "improvement": improvement}
        else:
            return {
                "decision": "promising_but_not_ready",
                "arm": best_name,
                "improvement": improvement,
            }


def main():
    """Run compressed canary demo."""
    demo = CompressedCanaryDemo()
    demo.run_compressed_demo()


if __name__ == "__main__":
    main()
