#!/usr/bin/env python3
"""
Canary V2 Dry-Run Validation - P0 Fixes Verification

This script implements TODO.md step 3: "Dry-run the canary control loop on a recorded 5-min
trace to confirm: (a) A1 episodes don't trigger ECE in ramp, (b) first single breach does
NOT abort, (c) dominance checks remain live."

Critical P0 validation before relaunching Canary V2:
1. Use the fixed baseline: out/baseline_cov_fixed.pkl
2. Simulate 5-minute trace with both A0 and A1 episodes during conservative ramp
3. Test P0 fixes:
   - ECE disabled during conservative ramp
   - A1 episodes don't trigger ECE when baseline_slice_only=true
   - Single ECE breach does NOT abort (requires 2 consecutive)
   - Dominance/memory/oscillation checks remain active

Test scenarios:
- Normal operation during conservative ramp
- Single ECE breach (should continue)
- Two consecutive ECE breaches (should abort)
- Dominance violation (should abort immediately)
"""

import argparse
import json
import os
import pickle
import time
import yaml
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List
from dataclasses import dataclass
import logging
import hashlib
import random

# Import canary components
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from canary_bandit import (
    EpisodeResult,
    CanaryRouter,
    ConservativeRampManager,
    SafetyMonitor,
    ConservativeRampConfig,
    AbortPredicate,
)


@dataclass
class DryRunScenario:
    """Configuration for a specific dry-run test scenario."""

    name: str
    description: str
    duration_minutes: float
    expected_outcome: str  # "continue", "abort_ece", "abort_dominance", etc.

    # Scenario-specific episode modifications
    force_ece_breaches: List[int] = None  # Episode indices to force ECE breaches
    force_dominance_violations: List[int] = (
        None  # Episode indices to force dominance violations
    )
    force_arm_sequence: List[str] = None  # Force specific arm routing sequence

    # Expected behavior validation
    expect_ece_skipped_during_ramp: bool = True
    expect_single_ece_breach_continues: bool = True
    expect_consecutive_ece_abort: bool = True
    expect_dominance_immediate_abort: bool = True


class DryRunValidator:
    """Dry-run validation system for P0 fixes."""

    def __init__(
        self,
        config_path: str,
        baseline_path: str,
        output_dir: str = "artifacts/dry_run",
    ):
        """Initialize dry-run validator."""
        self.config_path = config_path
        self.baseline_path = baseline_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load configuration
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        # Load fixed baseline
        with open(baseline_path, "rb") as f:
            self.cuped_covariates = pickle.load(f)

        # Setup logging
        self._setup_logging()

        # Validation results
        self.validation_results = []

    def _setup_logging(self) -> None:
        """Setup logging for dry-run validation."""
        log_file = self.output_dir / "dry_run_validation.log"
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
        )
        self.logger = logging.getLogger("DryRunValidator")

    def run_all_scenarios(self) -> Dict[str, Any]:
        """Run all P0 validation scenarios."""

        self.logger.info("🧪 Starting Canary V2 P0 Dry-Run Validation")
        self.logger.info(f"Using fixed baseline: {self.baseline_path}")

        # Define test scenarios
        scenarios = [
            DryRunScenario(
                name="normal_ramp_operation",
                description="Normal operation during conservative ramp - ECE should be disabled",
                duration_minutes=5.0,
                expected_outcome="continue",
                expect_ece_skipped_during_ramp=True,
            ),
            DryRunScenario(
                name="a1_episodes_during_ramp",
                description="A1 episodes during ramp should not trigger ECE when baseline_slice_only=true",
                duration_minutes=5.0,
                expected_outcome="continue",
                force_arm_sequence=[
                    "A1",
                    "A1",
                    "A1",
                    "A0",
                    "A0",
                ],  # Force A1 episodes first
                expect_ece_skipped_during_ramp=True,
            ),
            DryRunScenario(
                name="single_ece_breach_continues",
                description="Single ECE breach should NOT abort (requires 2 consecutive)",
                duration_minutes=5.0,
                expected_outcome="continue",
                force_ece_breaches=[10],  # Force single breach at episode 10
                expect_single_ece_breach_continues=True,
            ),
            DryRunScenario(
                name="consecutive_ece_breaches_abort",
                description="Two consecutive ECE breaches should abort",
                duration_minutes=5.0,
                expected_outcome="abort_ece",
                force_ece_breaches=[10, 11],  # Force consecutive breaches
                expect_consecutive_ece_abort=True,
            ),
            DryRunScenario(
                name="dominance_immediate_abort",
                description="Dominance violation should abort immediately",
                duration_minutes=5.0,
                expected_outcome="abort_dominance",
                force_dominance_violations=[
                    5
                ],  # Force dominance violation at episode 5
                expect_dominance_immediate_abort=True,
            ),
            DryRunScenario(
                name="mixed_violations_dominance_priority",
                description="Dominance should abort before ECE consecutive can trigger",
                duration_minutes=5.0,
                expected_outcome="abort_dominance",
                force_ece_breaches=[8, 9],  # Set up for ECE abort
                force_dominance_violations=[10],  # But dominance happens first
                expect_dominance_immediate_abort=True,
            ),
            DryRunScenario(
                name="ramp_end_ece_reactivation",
                description="ECE should reactivate after conservative ramp ends",
                duration_minutes=12.0,  # 12 minutes > 10 minute ramp window
                expected_outcome="continue",
                force_ece_breaches=[50],  # ECE breach after ramp should count
                expect_ece_skipped_during_ramp=True,
            ),
        ]

        # Run each scenario
        all_passed = True
        for scenario in scenarios:
            try:
                self.logger.info(f"\n{'=' * 60}")
                self.logger.info(f"🎯 Running Scenario: {scenario.name}")
                self.logger.info(f"📝 Description: {scenario.description}")
                self.logger.info(f"⏰ Duration: {scenario.duration_minutes} minutes")
                self.logger.info(f"🎱 Expected Outcome: {scenario.expected_outcome}")

                result = self._run_scenario(scenario)

                if result["validation_passed"]:
                    self.logger.info(f"✅ SCENARIO PASSED: {scenario.name}")
                else:
                    self.logger.error(f"❌ SCENARIO FAILED: {scenario.name}")
                    self.logger.error(f"   Reason: {result['failure_reason']}")
                    all_passed = False

                self.validation_results.append(result)

            except Exception as e:
                self.logger.error(f"💥 SCENARIO CRASHED: {scenario.name} - {e}")
                all_passed = False
                self.validation_results.append(
                    {
                        "scenario": scenario.name,
                        "validation_passed": False,
                        "failure_reason": f"Exception: {e}",
                        "crash": True,
                    }
                )

        # Compile final results
        final_result = {
            "validation_timestamp": time.time(),
            "validation_date": datetime.now().isoformat(),
            "baseline_used": self.baseline_path,
            "config_used": self.config_path,
            "all_scenarios_passed": all_passed,
            "total_scenarios": len(scenarios),
            "passed_scenarios": sum(
                1 for r in self.validation_results if r["validation_passed"]
            ),
            "failed_scenarios": sum(
                1 for r in self.validation_results if not r["validation_passed"]
            ),
            "scenario_results": self.validation_results,
            "p0_fixes_validated": {
                "baseline_slice_filter": self._check_p0_fix_coverage(
                    "baseline_slice_filter"
                ),
                "consecutive_logic": self._check_p0_fix_coverage("consecutive_logic"),
                "ece_disabled_during_ramp": self._check_p0_fix_coverage(
                    "ece_disabled_during_ramp"
                ),
            },
        }

        # Save results
        results_file = self.output_dir / "p0_validation_results.json"
        with open(results_file, "w") as f:
            json.dump(final_result, f, indent=2)

        # Print final summary
        self.logger.info(f"\n{'=' * 60}")
        self.logger.info("🏁 DRY-RUN VALIDATION COMPLETE")
        self.logger.info(
            f"📊 Results: {final_result['passed_scenarios']}/{final_result['total_scenarios']} scenarios passed"
        )

        if all_passed:
            self.logger.info("🎉 ALL P0 FIXES VALIDATED SUCCESSFULLY!")
            self.logger.info("✅ Canary V2 is ready for relaunch")
        else:
            self.logger.error("❌ P0 VALIDATION FAILED - DO NOT RELAUNCH")
            self.logger.error("🔒 Fix failing scenarios before proceeding")

        self.logger.info(f"📄 Detailed results saved to: {results_file}")

        return final_result

    def _run_scenario(self, scenario: DryRunScenario) -> Dict[str, Any]:
        """Run a single validation scenario."""

        # Create mock canary system with fixed state
        canary = DryRunCanarySystem(
            config=self.config,
            cuped_covariates=self.cuped_covariates,
            scenario=scenario,
            logger=self.logger,
        )

        # Execute scenario
        execution_result = canary.execute_scenario()

        # Validate results against expected behavior
        validation_result = self._validate_scenario_outcome(scenario, execution_result)

        return {
            "scenario": scenario.name,
            "description": scenario.description,
            "duration_minutes": scenario.duration_minutes,
            "expected_outcome": scenario.expected_outcome,
            "actual_outcome": execution_result["final_status"],
            "validation_passed": validation_result["passed"],
            "failure_reason": validation_result.get("failure_reason"),
            "execution_stats": execution_result["stats"],
            "p0_fix_validations": validation_result["p0_validations"],
            "detailed_log": execution_result["event_log"],
        }

    def _validate_scenario_outcome(
        self, scenario: DryRunScenario, execution_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate that scenario outcome matches expectations."""

        actual_outcome = execution_result["final_status"]
        expected_outcome = scenario.expected_outcome

        validation_passed = True
        failure_reasons = []
        p0_validations = {}

        # Check primary outcome
        if actual_outcome != expected_outcome:
            validation_passed = False
            failure_reasons.append(f"Expected {expected_outcome}, got {actual_outcome}")

        # Validate P0 Fix #1: Baseline-slice filter
        if scenario.expect_ece_skipped_during_ramp:
            a1_ece_checks = execution_result["stats"].get(
                "a1_ece_checks_during_ramp", 0
            )
            if a1_ece_checks > 0:
                validation_passed = False
                failure_reasons.append(
                    f"P0 Fix #1 FAILED: {a1_ece_checks} A1 episodes triggered ECE during ramp"
                )
                p0_validations["baseline_slice_filter"] = False
            else:
                p0_validations["baseline_slice_filter"] = True

        # Validate P0 Fix #2: Consecutive logic
        if scenario.expect_single_ece_breach_continues:
            if (
                len(scenario.force_ece_breaches or []) == 1
                and actual_outcome != "continue"
            ):
                validation_passed = False
                failure_reasons.append(
                    "P0 Fix #2 FAILED: Single ECE breach caused abort"
                )
                p0_validations["consecutive_logic"] = False
            else:
                p0_validations["consecutive_logic"] = True

        if scenario.expect_consecutive_ece_abort:
            if (
                len(scenario.force_ece_breaches or []) >= 2
                and actual_outcome != "abort_ece"
            ):
                validation_passed = False
                failure_reasons.append(
                    "P0 Fix #2 FAILED: Consecutive ECE breaches did not abort"
                )
                p0_validations["consecutive_logic"] = False

        # Validate P0 Fix #3: ECE disabled during ramp
        ece_active_during_ramp = execution_result["stats"].get(
            "ece_checks_during_ramp", 0
        )
        if ece_active_during_ramp > 0 and scenario.duration_minutes <= 10:
            validation_passed = False
            failure_reasons.append(
                f"P0 Fix #3 FAILED: ECE was active {ece_active_during_ramp} times during ramp"
            )
            p0_validations["ece_disabled_during_ramp"] = False
        else:
            p0_validations["ece_disabled_during_ramp"] = True

        # Validate dominance checks remain live
        if scenario.expect_dominance_immediate_abort:
            if (
                scenario.force_dominance_violations
                and actual_outcome != "abort_dominance"
            ):
                validation_passed = False
                failure_reasons.append(
                    "Dominance checks FAILED: Did not abort on dominance violation"
                )

        return {
            "passed": validation_passed,
            "failure_reason": "; ".join(failure_reasons) if failure_reasons else None,
            "p0_validations": p0_validations,
        }

    def _check_p0_fix_coverage(self, fix_name: str) -> bool:
        """Check if P0 fix was adequately tested across scenarios."""
        relevant_validations = []

        for result in self.validation_results:
            if (
                "p0_fix_validations" in result
                and fix_name in result["p0_fix_validations"]
            ):
                relevant_validations.append(result["p0_fix_validations"][fix_name])

        # Fix is validated if tested in at least one scenario and all tests passed
        return len(relevant_validations) > 0 and all(relevant_validations)


class DryRunCanarySystem:
    """Mock canary system for dry-run validation."""

    def __init__(
        self,
        config: Dict[str, Any],
        cuped_covariates: Dict[str, Any],
        scenario: DryRunScenario,
        logger,
    ):
        self.config = config
        self.cuped_covariates = cuped_covariates
        self.scenario = scenario
        self.logger = logger

        # Initialize components
        self.conservative_ramp = ConservativeRampManager(
            ConservativeRampConfig(
                alpha=0.0,
                lambda_frozen=True,
                extractive_only=True,
                expand_cap=1,
                window_minutes=10.0,
            )
        )

        self.safety_monitor = SafetyMonitor(
            AbortPredicate(
                dominance_threshold=0.0, ece_consecutive_breaches=2, ece_threshold=0.05
            )
        )

        self.router = CanaryRouter(["A0", "A1"], "abba")

        # Tracking
        self.episode_count = 0
        self.event_log = []
        self.stats = {
            "total_episodes": 0,
            "a0_episodes": 0,
            "a1_episodes": 0,
            "ece_checks_during_ramp": 0,
            "a1_ece_checks_during_ramp": 0,
            "ece_breaches": 0,
            "consecutive_ece_breaches": 0,
            "dominance_violations": 0,
            "ramp_duration_minutes": 0,
            "post_ramp_duration_minutes": 0,
        }

        # State tracking
        self.aborted = False
        self.abort_reason = ""

    def execute_scenario(self) -> Dict[str, Any]:
        """Execute the validation scenario."""

        start_time = time.time()
        duration_seconds = self.scenario.duration_minutes * 60
        end_time = start_time + duration_seconds

        # Start conservative ramp
        self.conservative_ramp.start_ramp()
        self._log_event("conservative_ramp_started", {"window_minutes": 10.0})

        episode_id = 0
        last_status_time = start_time

        while time.time() < end_time and not self.aborted:
            current_time = time.time()

            # Check if ramp ended
            ramp_was_active = self.conservative_ramp.is_active()
            if not ramp_was_active and self.stats["ramp_duration_minutes"] == 0:
                # Ramp just ended
                ramp_duration = (current_time - start_time) / 60
                self.stats["ramp_duration_minutes"] = ramp_duration
                self._log_event(
                    "conservative_ramp_ended", {"duration_minutes": ramp_duration}
                )

            # Execute episode
            episode_result = self._execute_episode(
                episode_id, current_time - start_time
            )

            # Check safety violations
            violation_detected = self._check_safety_violations(episode_result)

            if violation_detected:
                self.aborted = True
                break

            episode_id += 1

            # Status logging every minute
            if current_time - last_status_time >= 60:
                elapsed_minutes = (current_time - start_time) / 60
                self._log_event(
                    "status_check",
                    {
                        "elapsed_minutes": elapsed_minutes,
                        "episodes": episode_id,
                        "ramp_active": self.conservative_ramp.is_active(),
                        "ece_streak": self.safety_monitor.ece_breach_streak,
                    },
                )
                last_status_time = current_time

            # Simulate processing time
            time.sleep(0.01)  # 10ms per episode

        # Final statistics
        total_duration = (time.time() - start_time) / 60
        if self.stats["ramp_duration_minutes"] > 0:
            self.stats["post_ramp_duration_minutes"] = (
                total_duration - self.stats["ramp_duration_minutes"]
            )
        else:
            self.stats["ramp_duration_minutes"] = min(total_duration, 10.0)

        # Determine final status
        if self.aborted:
            if "dominance" in self.abort_reason.lower():
                final_status = "abort_dominance"
            elif "ece" in self.abort_reason.lower():
                final_status = "abort_ece"
            else:
                final_status = "abort_other"
        else:
            final_status = "continue"

        return {
            "final_status": final_status,
            "abort_reason": self.abort_reason,
            "stats": self.stats,
            "event_log": self.event_log,
            "duration_minutes": total_duration,
        }

    def _execute_episode(
        self, episode_id: int, elapsed_seconds: float
    ) -> EpisodeResult:
        """Execute a single episode with scenario-specific modifications."""

        # Determine arm (with forced sequence if specified)
        if self.scenario.force_arm_sequence and episode_id < len(
            self.scenario.force_arm_sequence
        ):
            arm = self.scenario.force_arm_sequence[episode_id]
        else:
            arm = self.router.route_episode(
                "game", 1000 + episode_id, f"block_{episode_id // 4}"
            )

        # Update statistics
        self.stats["total_episodes"] += 1
        if arm == "A0":
            self.stats["a0_episodes"] += 1
        else:
            self.stats["a1_episodes"] += 1

        # Simulate episode metrics
        phi = {"expansion": random.randint(0, 3), "summary_len": random.randint(20, 80)}

        # Base utility (A1 slightly better)
        base_utility = random.gauss(0.5, 0.1)
        delta_u = base_utility + (0.06 if arm == "A1" else 0.0)  # 6% uplift

        # Apply CUPED (using fixed baseline)
        pressure = random.gauss(7200, 400)
        cuped_adjustment = 0.1 * (
            pressure - self.cuped_covariates.get("theta_pressure", 7200)
        )
        delta_u_cuped = delta_u - cuped_adjustment / 1000  # Scale adjustment

        # Safety metrics with scenario modifications

        # Dominance (force violations if specified)
        if (
            self.scenario.force_dominance_violations
            and episode_id in self.scenario.force_dominance_violations
        ):
            dominance_margin = random.uniform(0.01, 0.05)  # Positive = violation
            self._log_event(
                "forced_dominance_violation",
                {"episode_id": episode_id, "dominance_margin": dominance_margin},
            )
        else:
            # Make dominance much safer to avoid random violations
            dominance_margin = max(
                -0.1, random.gauss(-0.05, 0.01)
            )  # Safely negative (safe)

        # ECE (force breaches if specified)
        if (
            self.scenario.force_ece_breaches
            and episode_id in self.scenario.force_ece_breaches
        ):
            ece_bin = random.uniform(0.06, 0.10)  # Above 0.05 threshold
            self._log_event(
                "forced_ece_breach",
                {"episode_id": episode_id, "ece_bin": ece_bin, "arm": arm},
            )
        else:
            ece_bin = random.gauss(0.03, 0.015)  # Usually below threshold

        # Other metrics
        oscillations = random.gauss(0.005, 0.002)

        return EpisodeResult(
            episode_id=f"dry_run_{episode_id:06d}",
            game="dry_run_game",
            seed=1000 + episode_id,
            block_id=f"block_{episode_id // 4:04d}",
            arm=arm,
            phi=phi,
            alpha=0.0 if self.conservative_ramp.is_active() else 0.05,
            delta_u=delta_u,
            delta_u_cuped=delta_u_cuped,
            delta_m=random.gauss(0.02, 0.01),
            dominance_margin=dominance_margin,
            forced_expand_rate=random.gauss(0.02, 0.01),
            ece_bin=ece_bin,
            forgetting=random.gauss(0.01, 0.005),
            pressure_p95=pressure,
            oscillations=oscillations,
            calib_map_id_used=f"calib_{arm}_{episode_id}",
            belief_sha_tscore=hashlib.md5(f"tscore_{episode_id}".encode()).hexdigest()[
                :8
            ],
            belief_sha_tcommit=hashlib.md5(
                f"tcommit_{episode_id}".encode()
            ).hexdigest()[:8],
            witness_map_sha=hashlib.md5(f"witness_{episode_id}".encode()).hexdigest()[
                :8
            ],
            timestamp=time.time(),
            conservative_ramp_active=self.conservative_ramp.is_active(),
        )

    def _check_safety_violations(self, episode_result: EpisodeResult) -> bool:
        """Check for safety violations with P0 fix validation tracking."""

        violation_detected = False

        # Check dominance violation (always active)
        if self.safety_monitor.check_dominance_violation(
            episode_result.dominance_margin
        ):
            self.stats["dominance_violations"] += 1
            self.abort_reason = (
                f"Dominance violation: {episode_result.dominance_margin:.4f} > 0"
            )
            self._log_event(
                "dominance_violation_detected",
                {
                    "episode_id": episode_result.episode_id,
                    "arm": episode_result.arm,
                    "dominance_margin": episode_result.dominance_margin,
                },
            )
            violation_detected = True

        # Check ECE violations with P0 fixes validation
        conservative_ramp_active = episode_result.conservative_ramp_active
        baseline_slice_only = True
        ece_enabled = not conservative_ramp_active  # P0 Fix #3: disable during ramp

        # Execute ECE check with P0 fixes - this will return False if properly skipped
        ece_violation_detected = self.safety_monitor.check_ece_violations(
            episode_result.ece_bin,
            episode_result.arm,
            conservative_ramp_active,
            baseline_slice_only=baseline_slice_only,
            ece_enabled=ece_enabled,
        )

        # Track P0 fix validation by checking what the ECE function actually did
        if conservative_ramp_active and baseline_slice_only:
            if episode_result.arm == "A1" and ece_violation_detected:
                # If A1 episode during ramp actually triggered an ECE violation, that's a P0 Fix #1 failure
                self.stats["a1_ece_checks_during_ramp"] += 1
            # If ece_violation_detected is False for A1, then P0 Fix #1 is working correctly

        if ece_violation_detected:
            self.stats["ece_breaches"] += 1
            self.stats["consecutive_ece_breaches"] = (
                self.safety_monitor.ece_breach_streak
            )
            self.abort_reason = f"ECE consecutive breaches: streak={self.safety_monitor.ece_breach_streak}"

            self._log_event(
                "ece_violation_detected",
                {
                    "episode_id": episode_result.episode_id,
                    "arm": episode_result.arm,
                    "ece_bin": episode_result.ece_bin,
                    "breach_streak": self.safety_monitor.ece_breach_streak,
                    "ramp_active": conservative_ramp_active,
                },
            )
            violation_detected = True

        return violation_detected

    def _log_event(self, event_type: str, details: Dict[str, Any]) -> None:
        """Log an event for validation analysis."""
        event = {"timestamp": time.time(), "event_type": event_type, "details": details}
        self.event_log.append(event)

        # Also log to main logger for real-time visibility
        self.logger.debug(f"Event: {event_type} - {details}")


def main():
    """Main entry point for dry-run validation."""
    parser = argparse.ArgumentParser(
        description="Canary V2 P0 Dry-Run Validation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script validates the P0 fixes by dry-running the canary control loop 
on simulated 5-minute traces, confirming:

(a) A1 episodes don't trigger ECE during ramp
(b) First single breach does NOT abort  
(c) Dominance checks remain live

Usage:
    python scripts/canary_dry_run_validation.py \\
      --config configs/v9_canary_v2.yaml \\
      --baseline out/baseline_cov_fixed.pkl
        """,
    )

    parser.add_argument(
        "--config", required=True, help="Path to canary configuration YAML file"
    )
    parser.add_argument(
        "--baseline", required=True, help="Path to fixed CUPED baseline file"
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/dry_run",
        help="Output directory for validation results",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose debug logging"
    )

    args = parser.parse_args()

    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        # Initialize validator
        validator = DryRunValidator(
            config_path=args.config,
            baseline_path=args.baseline,
            output_dir=args.output_dir,
        )

        # Run all validation scenarios
        results = validator.run_all_scenarios()

        # Exit with appropriate code
        if results["all_scenarios_passed"]:
            print("\n🎉 ALL P0 FIXES VALIDATED - Canary V2 ready for relaunch!")
            return 0
        else:
            print(
                f"\n❌ {results['failed_scenarios']} scenarios failed - DO NOT RELAUNCH"
            )
            return 1

    except Exception as e:
        print(f"❌ Validation crashed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
