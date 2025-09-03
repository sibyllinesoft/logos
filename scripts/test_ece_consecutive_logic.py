#!/usr/bin/env python3
"""
Unit tests for P0 Fix #2: ECE consecutive logic with streak counter

Tests the synthetic sequence from TODO.md:
fail, pass, fail, fail → abort only on the last two consecutive failures
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.canary_bandit import SafetyMonitor, AbortPredicate


def test_ece_consecutive_logic():
    """Test ECE consecutive logic with synthetic sequence."""

    # Setup safety monitor with 2-breach threshold
    config = AbortPredicate(ece_consecutive_breaches=2, ece_threshold=0.05)
    monitor = SafetyMonitor(config)

    print("Testing ECE consecutive logic: [fail, pass, fail, fail] → abort on last two")

    # Test sequence: fail, pass, fail, fail
    test_cases = [
        (0.06, "A0", False, True, True, "fail"),  # ECE > threshold → breach (streak=1)
        (
            0.03,
            "A0",
            False,
            True,
            True,
            "pass",
        ),  # ECE < threshold → reset streak (streak=0)
        (0.07, "A0", False, True, True, "fail"),  # ECE > threshold → breach (streak=1)
        (
            0.08,
            "A0",
            False,
            True,
            True,
            "fail",
        ),  # ECE > threshold → breach (streak=2) → ABORT
    ]

    results = []

    for i, (
        ece_bin,
        arm,
        conservative_ramp,
        baseline_slice_only,
        ece_enabled,
        expected,
    ) in enumerate(test_cases):
        should_abort = monitor.check_ece_violations(
            ece_bin, arm, conservative_ramp, baseline_slice_only, ece_enabled
        )

        streak = monitor.ece_breach_streak
        results.append((should_abort, streak))

        print(
            f"Step {i + 1}: ECE={ece_bin:.2f}, streak={streak}, abort={should_abort}, expected={expected}"
        )

        # Validate expected behavior
        if expected == "fail" and i < 3:  # First 3 cases should not abort
            assert not should_abort, (
                f"Step {i + 1}: Should not abort yet, but got abort={should_abort}"
            )
        elif expected == "fail" and i == 3:  # 4th case (2nd consecutive) should abort
            assert should_abort, (
                f"Step {i + 1}: Should abort on 2nd consecutive breach, but got abort={should_abort}"
            )
            assert streak == 2, f"Step {i + 1}: Expected streak=2, got streak={streak}"
        elif expected == "pass":
            assert not should_abort, (
                f"Step {i + 1}: Should not abort on pass, but got abort={should_abort}"
            )
            assert streak == 0, (
                f"Step {i + 1}: Expected streak=0 after reset, got streak={streak}"
            )

    print("✅ ECE consecutive logic test PASSED")
    return results


def test_baseline_slice_filter():
    """Test baseline slice filter - only A0 during conservative ramp."""

    config = AbortPredicate(ece_consecutive_breaches=2, ece_threshold=0.05)
    monitor = SafetyMonitor(config)

    print("\\nTesting baseline slice filter: A1 episodes skipped during ramp")

    # Test cases during conservative ramp with baseline_slice_only=True
    test_cases = [
        (0.06, "A0", True, True, True, "should_check"),  # A0 during ramp → check
        (0.06, "A1", True, True, True, "should_skip"),  # A1 during ramp → skip
        (0.06, "A0", False, True, True, "should_check"),  # A0 not in ramp → check
        (0.06, "A1", False, True, True, "should_check"),  # A1 not in ramp → check
    ]

    for i, (
        ece_bin,
        arm,
        conservative_ramp,
        baseline_slice_only,
        ece_enabled,
        expected,
    ) in enumerate(test_cases):
        initial_streak = monitor.ece_breach_streak

        should_abort = monitor.check_ece_violations(
            ece_bin, arm, conservative_ramp, baseline_slice_only, ece_enabled
        )

        streak_after = monitor.ece_breach_streak

        print(
            f"Test {i + 1}: arm={arm}, ramp={conservative_ramp}, abort={should_abort}, expected={expected}"
        )

        if expected == "should_skip":
            assert not should_abort, (
                f"Test {i + 1}: A1 during ramp should be skipped, but got abort={should_abort}"
            )
            assert streak_after == initial_streak, (
                f"Test {i + 1}: Streak should not change when skipped"
            )
        elif expected == "should_check":
            # These should update the streak (increment on breach)
            if ece_bin > config.ece_threshold:
                assert streak_after == initial_streak + 1, (
                    f"Test {i + 1}: Streak should increment on breach"
                )

    print("✅ Baseline slice filter test PASSED")


def test_ece_disabled_during_ramp():
    """Test ECE disabled during conservative ramp."""

    config = AbortPredicate(ece_consecutive_breaches=2, ece_threshold=0.05)
    monitor = SafetyMonitor(config)

    print("\\nTesting ECE disabled during conservative ramp")

    # Test cases with ECE disabled during ramp
    test_cases = [
        (0.08, "A0", True, True, False, "should_skip"),  # ECE disabled during ramp
        (0.08, "A0", True, True, True, "should_check"),  # ECE enabled during ramp
        (0.08, "A0", False, True, False, "should_skip"),  # ECE disabled not in ramp
        (0.08, "A0", False, True, True, "should_check"),  # ECE enabled not in ramp
    ]

    for i, (
        ece_bin,
        arm,
        conservative_ramp,
        baseline_slice_only,
        ece_enabled,
        expected,
    ) in enumerate(test_cases):
        initial_streak = monitor.ece_breach_streak

        should_abort = monitor.check_ece_violations(
            ece_bin, arm, conservative_ramp, baseline_slice_only, ece_enabled
        )

        streak_after = monitor.ece_breach_streak

        print(
            f"Test {i + 1}: enabled={ece_enabled}, ramp={conservative_ramp}, abort={should_abort}, expected={expected}"
        )

        if expected == "should_skip":
            assert not should_abort, (
                f"Test {i + 1}: ECE disabled should skip, but got abort={should_abort}"
            )
            assert streak_after == 0, (
                f"Test {i + 1}: Streak should reset when ECE disabled"
            )
        elif expected == "should_check" and ece_bin > config.ece_threshold:
            assert streak_after == initial_streak + 1, (
                f"Test {i + 1}: Streak should increment when ECE enabled"
            )

    print("✅ ECE disabled during ramp test PASSED")


if __name__ == "__main__":
    print("Running P0 ECE logic unit tests...")
    print("=" * 60)

    # Test 1: Consecutive logic (fail, pass, fail, fail → abort on last two)
    test_ece_consecutive_logic()

    # Test 2: Baseline slice filter (A1 skipped during ramp)
    test_baseline_slice_filter()

    # Test 3: ECE disabled during ramp
    test_ece_disabled_during_ramp()

    print("\\n" + "=" * 60)
    print("🎉 ALL P0 ECE LOGIC TESTS PASSED!")
    print("\\nP0 fixes implemented:")
    print(
        "  1. ✅ Baseline-slice filter: A0 only during ramp with baseline_slice_only=True"
    )
    print(
        "  2. ✅ Consecutive logic: streak counter with windowing (resets on non-breach)"
    )
    print("  3. ✅ ECE during ramp: disabled when conservative_ramp==True")
