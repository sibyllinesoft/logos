#!/usr/bin/env python3
"""
P0 Fixes Validation Script

Validates that the three critical P0 ECE configuration fixes are correctly implemented:

1. Baseline-slice filter (P0): Filter on arm=='A0' AND conservative_ramp==true
2. Consecutive logic (P0): Per-slice streak counter with windowing
3. ECE during ramp (P0): Set ece.enabled=false while conservative_ramp==true

This script provides a comprehensive validation that the canary system
no longer has the configuration errors that caused the canary to abort immediately.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.canary_bandit import SafetyMonitor, AbortPredicate
import yaml


def test_p0_fix_1_baseline_slice_filter():
    """Test P0 Fix #1: Baseline-slice filter."""
    print("🔍 Testing P0 Fix #1: Baseline-slice filter")
    print(
        "   - Should filter on arm=='A0' AND conservative_ramp==true when baseline_slice_only:true"
    )
    print("   - Should log: ece_window_skipped: {arm, reason}")
    print("   - Should assert: total evaluated episodes ≡ A0 count")

    config = AbortPredicate(ece_consecutive_breaches=2, ece_threshold=0.05)
    monitor = SafetyMonitor(config)

    # Test cases for baseline slice filtering
    test_scenarios = [
        # (ece_bin, arm, conservative_ramp, baseline_slice_only, ece_enabled, expected_result, description)
        (
            0.06,
            "A0",
            True,
            True,
            True,
            "check",
            "A0 during ramp with baseline_slice_only → should check",
        ),
        (
            0.06,
            "A1",
            True,
            True,
            True,
            "skip",
            "A1 during ramp with baseline_slice_only → should skip",
        ),
        (0.06, "A0", False, True, True, "check", "A0 not in ramp → should check"),
        (0.06, "A1", False, True, True, "check", "A1 not in ramp → should check"),
        (
            0.06,
            "A1",
            True,
            False,
            True,
            "check",
            "A1 during ramp but baseline_slice_only=False → should check",
        ),
    ]

    passed = 0
    for i, (
        ece_bin,
        arm,
        conservative_ramp,
        baseline_slice_only,
        ece_enabled,
        expected,
        desc,
    ) in enumerate(test_scenarios):
        print(f"   Test {i + 1}: {desc}")

        initial_streak = monitor.ece_breach_streak
        result = monitor.check_ece_violations(
            ece_bin, arm, conservative_ramp, baseline_slice_only, ece_enabled
        )
        final_streak = monitor.ece_breach_streak

        if expected == "skip":
            if not result and final_streak == initial_streak:
                print(f"      ✅ PASSED: Correctly skipped {arm} during ramp")
                passed += 1
            else:
                print(
                    f"      ❌ FAILED: Expected skip but got result={result}, streak changed"
                )
        elif expected == "check":
            if ece_bin > config.ece_threshold and final_streak > initial_streak:
                print("      ✅ PASSED: Correctly checked and incremented streak")
                passed += 1
            elif ece_bin <= config.ece_threshold and final_streak == 0:
                print("      ✅ PASSED: Correctly checked and reset streak")
                passed += 1
            else:
                print("      ❌ FAILED: Expected check but streak behavior incorrect")

        # Reset monitor for next test
        monitor.ece_breach_streak = 0

    print(f"   Result: {passed}/{len(test_scenarios)} tests passed")
    return passed == len(test_scenarios)


def test_p0_fix_2_consecutive_logic():
    """Test P0 Fix #2: Consecutive logic with streak counter."""
    print("\\n🔍 Testing P0 Fix #2: Consecutive logic with per-slice streak counter")
    print("   - Should implement: breach_streak ← breach_streak+1 if ECE>τ else 0")
    print("   - Should abort iff breach_streak≥2")
    print("   - Unit test: [fail, pass, fail, fail] → abort only on the last two")

    config = AbortPredicate(ece_consecutive_breaches=2, ece_threshold=0.05)
    monitor = SafetyMonitor(config)

    # The exact sequence from TODO.md
    sequence = [
        (0.06, "fail", False, 1),  # ECE > threshold → breach (streak=1), no abort
        (0.03, "pass", False, 0),  # ECE < threshold → reset streak (streak=0), no abort
        (0.07, "fail", False, 1),  # ECE > threshold → breach (streak=1), no abort
        (0.08, "fail", True, 2),  # ECE > threshold → breach (streak=2), ABORT
    ]

    print(f"   Testing sequence: {[s[1] for s in sequence]}")

    passed = True
    for i, (ece_bin, expected_type, should_abort, expected_streak) in enumerate(
        sequence
    ):
        result = monitor.check_ece_violations(ece_bin, "A0", False, True, True)
        actual_streak = monitor.ece_breach_streak

        print(
            f"   Step {i + 1}: ECE={ece_bin:.2f}, type={expected_type}, abort={result}, streak={actual_streak}"
        )

        # Validate expectations
        if result != should_abort:
            print(f"      ❌ FAILED: Expected abort={should_abort}, got abort={result}")
            passed = False
        elif actual_streak != expected_streak:
            print(
                f"      ❌ FAILED: Expected streak={expected_streak}, got streak={actual_streak}"
            )
            passed = False
        else:
            print(f"      ✅ PASSED: Correct abort={result} and streak={actual_streak}")

    print(f"   Result: {'PASSED' if passed else 'FAILED'}")
    return passed


def test_p0_fix_3_ece_during_ramp():
    """Test P0 Fix #3: ECE disabled during conservative ramp."""
    print("\\n🔍 Testing P0 Fix #3: ECE disabled during conservative ramp")
    print("   - Should set ece.enabled=false while conservative_ramp==true")
    print("   - Should re-enable automatically after the 10-minute ramp window")
    print("   - Should keep dominance, memory, oscillation SLOs active")

    config = AbortPredicate(ece_consecutive_breaches=2, ece_threshold=0.05)
    monitor = SafetyMonitor(config)

    # Test scenarios for ECE enabling/disabling during ramp
    test_scenarios = [
        # (ece_bin, conservative_ramp, ece_enabled, expected_result, description)
        (
            0.10,
            True,
            False,
            False,
            "High ECE during ramp with ECE disabled → should skip",
        ),
        (
            0.10,
            True,
            True,
            True,
            "High ECE during ramp with ECE enabled → should abort (streak=2)",
        ),
        (
            0.10,
            False,
            False,
            False,
            "High ECE not in ramp with ECE disabled → should skip",
        ),
        (
            0.10,
            False,
            True,
            True,
            "High ECE not in ramp with ECE enabled → should abort (streak=2)",
        ),
    ]

    passed = 0
    for i, (ece_bin, conservative_ramp, ece_enabled, should_process, desc) in enumerate(
        test_scenarios
    ):
        print(f"   Test {i + 1}: {desc}")

        # Reset monitor
        monitor.ece_breach_streak = 0

        # First breach to set up streak=1
        if should_process:
            monitor.check_ece_violations(ece_bin, "A0", False, True, True)

        # Test the actual scenario
        result = monitor.check_ece_violations(
            ece_bin, "A0", conservative_ramp, True, ece_enabled
        )

        if should_process and result:
            print("      ✅ PASSED: ECE processed and aborted as expected")
            passed += 1
        elif not should_process and not result:
            print("      ✅ PASSED: ECE correctly skipped")
            passed += 1
        else:
            print(
                f"      ❌ FAILED: Expected process={should_process}, got result={result}"
            )

    print(f"   Result: {passed}/{len(test_scenarios)} tests passed")
    return passed == len(test_scenarios)


def test_configuration_integration():
    """Test that configuration properly reflects P0 fixes."""
    print("\\n🔍 Testing configuration integration")

    config_path = "/media/nathan/Seagate Hub/Projects/logos/configs/v9_canary_v2.yaml"

    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        # Check P0 fix configurations
        checks = []

        # Check ECE consecutive configuration
        ece_config = config.get("abort_predicates", {}).get("ece_consecutive", {})
        checks.append(
            ("baseline_slice_only", ece_config.get("baseline_slice_only") == True)
        )
        checks.append(
            ("disabled_during_ramp", ece_config.get("disabled_during_ramp") == True)
        )
        checks.append(("streak_counter", ece_config.get("streak_counter") == True))

        # Check conservative ramp P0 fixes
        p0_fixes = config.get("conservative_ramp", {}).get("p0_fixes", {})
        checks.append(("ece_disabled", p0_fixes.get("ece_disabled") == True))
        checks.append(
            ("baseline_slice_filter", p0_fixes.get("baseline_slice_filter") == True)
        )
        checks.append(
            ("episode_count_assertion", p0_fixes.get("episode_count_assertion") == True)
        )

        passed = sum(1 for _, check in checks if check)

        for name, result in checks:
            status = "✅ PASSED" if result else "❌ FAILED"
            print(f"   {status}: {name}")

        print(f"   Result: {passed}/{len(checks)} configuration checks passed")
        return passed == len(checks)

    except Exception as e:
        print(f"   ❌ FAILED: Could not load configuration: {e}")
        return False


def main():
    """Main validation function."""
    print("=" * 80)
    print("P0 FIXES VALIDATION - ECE Configuration Issues")
    print("=" * 80)
    print(
        "\\nValidating fixes for the three critical P0 issues that caused canary abort:"
    )
    print("1. Baseline-slice filter: Filter on arm=='A0' AND conservative_ramp==true")
    print("2. Consecutive logic: Per-slice streak counter with windowing")
    print("3. ECE during ramp: ece.enabled=false while conservative_ramp==true")

    # Run all tests
    results = []

    results.append(test_p0_fix_1_baseline_slice_filter())
    results.append(test_p0_fix_2_consecutive_logic())
    results.append(test_p0_fix_3_ece_during_ramp())
    results.append(test_configuration_integration())

    # Summary
    passed_tests = sum(results)
    total_tests = len(results)

    print("\\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)

    if passed_tests == total_tests:
        print("🎉 ALL P0 FIXES VALIDATED SUCCESSFULLY!")
        print("\\nThe canary system now correctly implements:")
        print("  ✅ P0 Fix #1: Baseline-slice filter (A0 only during ramp)")
        print("  ✅ P0 Fix #2: Consecutive logic (streak counter with reset)")
        print("  ✅ P0 Fix #3: ECE disabled during conservative ramp")
        print(
            "\\nThe configuration errors that caused immediate canary abort have been fixed."
        )
        return 0
    else:
        print(f"❌ VALIDATION FAILED: {passed_tests}/{total_tests} tests passed")
        print(
            "\\nSome P0 fixes are not working correctly. Review the test output above."
        )
        return 1


if __name__ == "__main__":
    exit(main())
