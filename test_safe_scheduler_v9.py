#!/usr/bin/env python3
"""
V9 Safe Scheduler Comprehensive Test
Test all TODO.md Step 4 requirements:

1. α-schedule: α_{t+1} = clip(α_t + κ·1[safety_ok ∧ ΔÛ_base ≥ 0] - κ_d·1[¬safety_ok], 0, α_max)
2. Safety condition: safety_ok := (dominance=0 ∧ ECE≤δ_ece ∧ forgetting≤0.02)
3. Constrained Thompson sampling with baseline slice reward isolation
4. Block randomization (ABBA pattern) to neutralize warm-cache effects
5. Complete telemetry: {α_t, w_t, VI_t} logging
6. Integration with freeze/provenance and variety systems

Success criteria: "scheduler logs {α_t, w_t, VI_t}; never increases α when any SLO is red"
"""

import asyncio
import json
import time
from pathlib import Path
from typing import Dict

from simulator.safe_scheduler import SafeScheduler, SafetyConditions, AlphaScheduleState
from simulator.safe_scheduler_integration import (
    SafeSchedulerIntegrator,
    IntegrationConfig,
    IntegrationMode,
    generate_episode_with_safe_scheduling,
)
from lrm.instrumentation.freeze_provenance import create_a1_freeze


class SafeSchedulerValidator:
    """Comprehensive validator for V9 Safe Scheduler implementation"""

    def __init__(self):
        self.test_results = {}
        self.scheduler = None
        self.integrator = None

    def run_all_tests(self) -> Dict[str, bool]:
        """Run all TODO.md Step 4 validation tests"""
        print("🔍 V9 Safe Scheduler Validation - TODO.md Step 4")
        print("=" * 60)

        # Test 1: α-schedule implementation
        print("\n1. Testing α-schedule implementation...")
        self.test_results["alpha_schedule"] = self.test_alpha_schedule()

        # Test 2: Safety conditions
        print("\n2. Testing safety conditions...")
        self.test_results["safety_conditions"] = self.test_safety_conditions()

        # Test 3: Thompson sampling constraints
        print("\n3. Testing constrained Thompson sampling...")
        self.test_results["thompson_sampling"] = self.test_thompson_sampling()

        # Test 4: Block randomization
        print("\n4. Testing block randomization...")
        self.test_results["block_randomization"] = self.test_block_randomization()

        # Test 5: Telemetry logging
        print("\n5. Testing telemetry logging...")
        self.test_results["telemetry_logging"] = self.test_telemetry_logging()

        # Test 6: Integration with existing systems
        print("\n6. Testing system integration...")
        self.test_results["system_integration"] = self.test_system_integration()

        # Test 7: Success criteria validation
        print("\n7. Testing success criteria...")
        self.test_results["success_criteria"] = self.test_success_criteria()

        return self.test_results

    def test_alpha_schedule(self) -> bool:
        """Test α-schedule per TODO.md formula"""
        print(
            "  Testing α-schedule formula: α_{t+1} = clip(α_t + κ·1[safety_ok ∧ ΔÛ_base ≥ 0] - κ_d·1[¬safety_ok], 0, α_max)"
        )

        # Initialize α-schedule
        alpha_schedule = AlphaScheduleState()
        alpha_schedule.alpha_t = 0.1
        alpha_schedule.kappa = 0.02
        alpha_schedule.kappa_d = 0.05
        alpha_schedule.alpha_max = 0.5

        tests_passed = 0
        total_tests = 6

        # Test 1: Safe with positive uplift (should increase)
        initial_alpha = alpha_schedule.alpha_t
        new_alpha = alpha_schedule.update_alpha(
            safety_ok=True, delta_uplift_baseline=0.05
        )
        if new_alpha == initial_alpha + alpha_schedule.kappa:
            print("    ✓ Safe + positive uplift increases α")
            tests_passed += 1
        else:
            print(
                f"    ❌ Safe + positive uplift: expected {initial_alpha + alpha_schedule.kappa}, got {new_alpha}"
            )

        # Test 2: Safe with negative uplift (should not increase)
        initial_alpha = alpha_schedule.alpha_t
        new_alpha = alpha_schedule.update_alpha(
            safety_ok=True, delta_uplift_baseline=-0.02
        )
        if new_alpha == initial_alpha:
            print("    ✓ Safe + negative uplift keeps α unchanged")
            tests_passed += 1
        else:
            print(
                f"    ❌ Safe + negative uplift: expected {initial_alpha}, got {new_alpha}"
            )

        # Test 3: Unsafe (should decrease)
        initial_alpha = alpha_schedule.alpha_t
        new_alpha = alpha_schedule.update_alpha(
            safety_ok=False, delta_uplift_baseline=0.05
        )
        if new_alpha == initial_alpha - alpha_schedule.kappa_d:
            print("    ✓ Unsafe decreases α")
            tests_passed += 1
        else:
            print(
                f"    ❌ Unsafe: expected {initial_alpha - alpha_schedule.kappa_d}, got {new_alpha}"
            )

        # Test 4: Clipping to 0
        alpha_schedule.alpha_t = 0.01
        new_alpha = alpha_schedule.update_alpha(
            safety_ok=False, delta_uplift_baseline=0.0
        )
        if new_alpha == 0.0:
            print("    ✓ α clips to 0 when would go negative")
            tests_passed += 1
        else:
            print(f"    ❌ α clipping to 0: expected 0.0, got {new_alpha}")

        # Test 5: Clipping to α_max
        alpha_schedule.alpha_t = 0.49
        new_alpha = alpha_schedule.update_alpha(
            safety_ok=True, delta_uplift_baseline=0.05
        )
        if new_alpha == alpha_schedule.alpha_max:
            print("    ✓ α clips to α_max when would exceed")
            tests_passed += 1
        else:
            print(
                f"    ❌ α clipping to max: expected {alpha_schedule.alpha_max}, got {new_alpha}"
            )

        # Test 6: History tracking
        if len(alpha_schedule.alpha_history) > 0:
            print("    ✓ α-schedule history tracked")
            tests_passed += 1
        else:
            print("    ❌ α-schedule history not tracked")

        return tests_passed == total_tests

    def test_safety_conditions(self) -> bool:
        """Test safety conditions per TODO.md"""
        print("  Testing safety_ok := (dominance=0 ∧ ECE≤δ_ece ∧ forgetting≤0.02)")

        tests_passed = 0
        total_tests = 4

        # Test 1: All safe conditions
        conditions = SafetyConditions()
        conditions.dominance_count = 0
        conditions.ece_score = 0.03
        conditions.forgetting_rate = 0.01

        if conditions.is_safe():
            print("    ✓ All conditions safe returns True")
            tests_passed += 1
        else:
            print("    ❌ All conditions safe should return True")

        # Test 2: Dominance violation
        conditions.dominance_count = 1
        if not conditions.is_safe():
            print("    ✓ Dominance violation returns False")
            tests_passed += 1
        else:
            print("    ❌ Dominance violation should return False")

        # Test 3: ECE violation
        conditions.dominance_count = 0
        conditions.ece_score = 0.06
        if not conditions.is_safe():
            print("    ✓ ECE violation returns False")
            tests_passed += 1
        else:
            print("    ❌ ECE violation should return False")

        # Test 4: Forgetting violation
        conditions.ece_score = 0.02
        conditions.forgetting_rate = 0.03
        if not conditions.is_safe():
            print("    ✓ Forgetting violation returns False")
            tests_passed += 1
        else:
            print("    ❌ Forgetting violation should return False")

        return tests_passed == total_tests

    def test_thompson_sampling(self) -> bool:
        """Test constrained Thompson sampling"""
        print("  Testing constrained Thompson sampling with baseline slice rewards")

        if not self.scheduler:
            self.scheduler = SafeScheduler()

        tests_passed = 0
        total_tests = 4

        # Test 1: Safety constraints exist
        if len(self.scheduler.thompson_sampler.safety_constraints) > 0:
            print("    ✓ Safety constraints configured")
            tests_passed += 1
        else:
            print("    ❌ No safety constraints configured")

        # Test 2: Baseline slice filter exists
        if self.scheduler.thompson_sampler.baseline_slice_filter is not None:
            print("    ✓ Baseline slice filter configured")
            tests_passed += 1
        else:
            print("    ❌ Baseline slice filter not configured")

        # Test 3: Arm selection with constraints
        safe_metrics = {
            "dominance_violations": 0,
            "ece_score": 0.02,
            "forgetting_rate": 0.01,
        }

        selected_arm = self.scheduler.thompson_sampler.sample_arm(safe_metrics)
        if selected_arm in self.scheduler.thompson_sampler.arm_names:
            print("    ✓ Arm selection works with safe metrics")
            tests_passed += 1
        else:
            print("    ❌ Arm selection failed with safe metrics")

        # Test 4: Constraint violation handling
        unsafe_metrics = {
            "dominance_violations": 1,
            "ece_score": 0.08,
            "forgetting_rate": 0.05,
        }

        is_safe, violations = self.scheduler.thompson_sampler.check_safety_constraints(
            "variety", unsafe_metrics
        )
        if not is_safe and len(violations) > 0:
            print("    ✓ Unsafe metrics detected by constraints")
            tests_passed += 1
        else:
            print("    ❌ Unsafe metrics not properly detected")

        return tests_passed == total_tests

    def test_block_randomization(self) -> bool:
        """Test block randomization ABBA pattern"""
        print("  Testing block randomization with ABBA pattern")

        if not self.scheduler:
            self.scheduler = SafeScheduler()

        tests_passed = 0
        total_tests = 4

        # Test 1: ABBA pattern configuration
        expected_pattern = ["baseline", "variety", "variety", "baseline"]
        if self.scheduler.block_randomizer.pattern == expected_pattern:
            print("    ✓ ABBA pattern configured correctly")
            tests_passed += 1
        else:
            print(
                f"    ❌ Wrong pattern: expected {expected_pattern}, got {self.scheduler.block_randomizer.pattern}"
            )

        # Test 2: Block assignment
        arm1, block_id1 = self.scheduler.block_randomizer.get_next_assignment(
            "mastermind", 123
        )
        if arm1 == "baseline" and "mastermind" in block_id1:
            print("    ✓ First assignment correct")
            tests_passed += 1
        else:
            print(f"    ❌ First assignment incorrect: {arm1}, {block_id1}")

        # Test 3: ABBA sequence
        assignments = []
        for _ in range(4):  # Complete one block
            arm, _ = self.scheduler.block_randomizer.get_next_assignment(
                "mastermind", 456
            )
            assignments.append(arm)

        if assignments == expected_pattern:
            print("    ✓ Complete ABBA sequence correct")
            tests_passed += 1
        else:
            print(
                f"    ❌ ABBA sequence incorrect: expected {expected_pattern}, got {assignments}"
            )

        # Test 4: Block completion
        balance = self.scheduler.block_randomizer.get_randomization_balance()
        if balance["total_blocks"] > 0:
            print("    ✓ Block randomization tracking works")
            tests_passed += 1
        else:
            print("    ❌ Block randomization tracking failed")

        return tests_passed == total_tests

    def test_telemetry_logging(self) -> bool:
        """Test required telemetry logging per TODO.md"""
        print("  Testing telemetry logging: {α_t, w_t, VI_t}")

        if not self.scheduler:
            self.scheduler = SafeScheduler()
            # Create required freeze snapshot
            create_a1_freeze()

        tests_passed = 0
        total_tests = 4

        # Test 1: Schedule episode and check logging
        result = self.scheduler.schedule_episode("mastermind")

        required_fields = ["alpha_t", "weights_t", "variety_index_t"]
        has_all_fields = all(field in result for field in required_fields)

        if has_all_fields:
            print("    ✓ Required telemetry fields present: α_t, w_t, VI_t")
            tests_passed += 1
        else:
            missing = [f for f in required_fields if f not in result]
            print(f"    ❌ Missing telemetry fields: {missing}")

        # Test 2: α_t logging
        if (
            isinstance(result["alpha_t"], (int, float))
            and 0.0 <= result["alpha_t"] <= 1.0
        ):
            print("    ✓ α_t properly logged")
            tests_passed += 1
        else:
            print(f"    ❌ α_t improperly logged: {result['alpha_t']}")

        # Test 3: w_t logging
        if isinstance(result["weights_t"], list) and len(result["weights_t"]) > 0:
            print("    ✓ w_t (weights) properly logged")
            tests_passed += 1
        else:
            print(f"    ❌ w_t improperly logged: {result['weights_t']}")

        # Test 4: VI_t logging
        if isinstance(result["variety_index_t"], (int, float)):
            print("    ✓ VI_t (variety index) properly logged")
            tests_passed += 1
        else:
            print(f"    ❌ VI_t improperly logged: {result['variety_index_t']}")

        return tests_passed == total_tests

    def test_system_integration(self) -> bool:
        """Test integration with freeze/provenance and variety systems"""
        print("  Testing integration with freeze/provenance and variety systems")

        tests_passed = 0
        total_tests = 4

        # Ensure freeze snapshot exists for testing
        try:
            create_a1_freeze()
        except:
            pass  # May already exist

        # Test 1: Create A1 freeze
        try:
            snapshot = create_a1_freeze()
            if snapshot and snapshot.build_id:
                print("    ✓ A1 freeze/provenance integration works")
                tests_passed += 1
            else:
                print("    ❌ A1 freeze creation failed")
        except Exception as e:
            print(f"    ❌ A1 freeze creation error: {e}")

        # Test 2: Integration layer
        try:
            config = IntegrationConfig(mode=IntegrationMode.SHADOW_ONLY)
            integrator = SafeSchedulerIntegrator(config)
            integrator.start_integration()

            result = integrator.schedule_episode_with_integration("mastermind")
            if "integration" in result and "episode_header" in result:
                print("    ✓ Integration layer works")
                tests_passed += 1
                self.integrator = integrator
            else:
                print("    ❌ Integration layer missing required fields")
        except Exception as e:
            print(f"    ❌ Integration layer error: {e}")

        # Test 3: Compatibility layer
        try:
            compat_result = generate_episode_with_safe_scheduling("battleship")
            required_keys = [
                "episode_id",
                "variety_metrics",
                "safety_metrics",
                "provenance",
            ]
            if all(key in compat_result for key in required_keys):
                print("    ✓ Compatibility layer works")
                tests_passed += 1
            else:
                print("    ❌ Compatibility layer missing required keys")
        except Exception as e:
            print(f"    ❌ Compatibility layer error: {e}")

        # Test 4: Variety system integration
        if not self.scheduler:
            self.scheduler = SafeScheduler()

        try:
            # Test variety sampling integration
            result = self.scheduler.schedule_episode("crafting")
            if (
                "sampling_result" in result
                and result["sampling_result"]["budget_satisfied"] is not None
            ):
                print("    ✓ Variety system integration works")
                tests_passed += 1
            else:
                print("    ❌ Variety system integration failed")
        except Exception as e:
            print(f"    ❌ Variety system integration error: {e}")

        return tests_passed == total_tests

    def test_success_criteria(self) -> bool:
        """Test TODO.md success criteria: never increases α when any SLO is red"""
        print("  Testing success criteria: never increases α when any SLO is red")

        if not self.scheduler:
            self.scheduler = SafeScheduler()
            # Create required freeze snapshot
            try:
                create_a1_freeze()
            except:
                pass

        tests_passed = 0
        total_tests = 3

        # Test 1: α does not increase with safety violations
        # Force unsafe conditions
        unsafe_metrics = {
            "dominance_violations": 1,  # Critical violation
            "ece_score": 0.08,
            "forgetting_rate": 0.03,
            "delta_uplift_baseline": 0.05,  # Positive uplift but unsafe
        }

        self.scheduler.update_safety_conditions(unsafe_metrics)
        initial_alpha = self.scheduler.alpha_schedule.alpha_t

        # Try to schedule episode (should not increase α due to safety)
        result = self.scheduler.schedule_episode("mastermind")

        if result["alpha_t"] <= initial_alpha:
            print("    ✓ α does not increase with safety violations")
            tests_passed += 1
        else:
            print(
                f"    ❌ α increased despite safety violations: {initial_alpha} → {result['alpha_t']}"
            )

        # Test 2: Circuit breaker activation on dominance violation
        if self.scheduler.circuit_breaker_active or result["circuit_breaker_active"]:
            print("    ✓ Circuit breaker activated on dominance violation")
            tests_passed += 1
        else:
            print("    ❌ Circuit breaker not activated on dominance violation")

        # Test 3: Complete success criteria validation
        validation = self.scheduler.validate_todo_requirements()
        success_count = sum(1 for passed in validation.values() if passed)
        total_requirements = len(validation)

        if success_count >= total_requirements * 0.9:  # 90% pass rate
            print(
                f"    ✓ Overall requirements validation: {success_count}/{total_requirements} passed"
            )
            tests_passed += 1
        else:
            print(
                f"    ❌ Requirements validation insufficient: {success_count}/{total_requirements} passed"
            )
            failed = [req for req, passed in validation.items() if not passed]
            print(f"      Failed requirements: {failed}")

        return tests_passed == total_tests

    def print_test_summary(self):
        """Print comprehensive test summary"""
        print("\n" + "=" * 60)
        print("📊 V9 SAFE SCHEDULER VALIDATION SUMMARY")
        print("=" * 60)

        total_tests = len(self.test_results)
        passed_tests = sum(1 for passed in self.test_results.values() if passed)

        print(f"\nOverall Results: {passed_tests}/{total_tests} test suites passed")

        for test_name, passed in self.test_results.items():
            status = "✓ PASS" if passed else "❌ FAIL"
            print(f"  {status} {test_name}")

        # TODO.md Step 4 specific validation
        print("\n🎯 TODO.md Step 4 Requirements:")

        success_criteria = [
            (
                "α-schedule formula implemented",
                self.test_results.get("alpha_schedule", False),
            ),
            (
                "Safety conditions enforced",
                self.test_results.get("safety_conditions", False),
            ),
            (
                "Thompson sampling constrained",
                self.test_results.get("thompson_sampling", False),
            ),
            (
                "Block randomization ABBA",
                self.test_results.get("block_randomization", False),
            ),
            (
                "Telemetry {α_t, w_t, VI_t} logged",
                self.test_results.get("telemetry_logging", False),
            ),
            (
                "System integration complete",
                self.test_results.get("system_integration", False),
            ),
            (
                "Never increases α when SLO red",
                self.test_results.get("success_criteria", False),
            ),
        ]

        for criteria, passed in success_criteria:
            status = "✓" if passed else "❌"
            print(f"  {status} {criteria}")

        # Final verdict
        all_passed = all(self.test_results.values())

        if all_passed:
            print("\n🎉 SUCCESS: All V9 Safe Scheduler requirements validated!")
            print("   Ready for TODO.md Step 4 completion.")
        else:
            print("\n⚠️  ISSUES DETECTED: Some requirements need attention.")
            failed_suites = [
                name for name, passed in self.test_results.items() if not passed
            ]
            print(f"   Failed test suites: {failed_suites}")

        print(
            "\nDone when: scheduler logs {α_t, w_t, VI_t}; never increases α when any SLO is red."
        )
        print(f"Status: {'COMPLETE' if all_passed else 'NEEDS WORK'}")


async def main():
    """Run comprehensive V9 Safe Scheduler validation"""
    validator = SafeSchedulerValidator()

    # Run all validation tests
    results = validator.run_all_tests()

    # Print summary
    validator.print_test_summary()

    # Export validation report
    report = {
        "timestamp": time.time(),
        "version": "v9-step4",
        "test_results": results,
        "overall_success": all(results.values()),
        "todo_requirements_met": {
            "alpha_schedule": results.get("alpha_schedule", False),
            "safety_conditions": results.get("safety_conditions", False),
            "thompson_sampling": results.get("thompson_sampling", False),
            "block_randomization": results.get("block_randomization", False),
            "telemetry_logging": results.get("telemetry_logging", False),
            "system_integration": results.get("system_integration", False),
            "success_criteria": results.get("success_criteria", False),
        },
    }

    # Save validation report
    report_file = Path("artifacts/safe_scheduler/validation_report.json")
    report_file.parent.mkdir(parents=True, exist_ok=True)

    with open(report_file, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n📄 Validation report saved: {report_file}")

    return all(results.values())


if __name__ == "__main__":
    import sys

    success = asyncio.run(main())
    sys.exit(0 if success else 1)
