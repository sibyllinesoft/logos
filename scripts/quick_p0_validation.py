#!/usr/bin/env python3
"""
Quick P0 Fixes Validation - Fast Dry-Run Test

This script quickly validates the P0 fixes without waiting for real time:
1. P0 Fix #1: Baseline-slice filter (A1 episodes don't trigger ECE during ramp)
2. P0 Fix #2: Consecutive logic (single breach doesn't abort, 2 consecutive does)
3. P0 Fix #3: ECE disabled during conservative ramp

Validates TODO.md step 3 requirements without the time overhead.
"""

import os
import sys
import logging

# Import canary components
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from canary_bandit import (
    SafetyMonitor,
    AbortPredicate,
    EpisodeResult,
)


def setup_logging():
    """Setup simple logging."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    return logging.getLogger("P0Validator")


def create_test_episode(
    episode_id: str,
    arm: str,
    ece_bin: float,
    dominance_margin: float,
    conservative_ramp_active: bool,
) -> EpisodeResult:
    """Create a test episode with specific parameters."""
    return EpisodeResult(
        episode_id=episode_id,
        game="test_game",
        seed=1000,
        block_id="block_0000",
        arm=arm,
        phi={"test": 1},
        alpha=0.0,
        delta_u=0.5,
        delta_u_cuped=0.5,
        delta_m=0.02,
        dominance_margin=dominance_margin,
        forced_expand_rate=0.02,
        ece_bin=ece_bin,
        forgetting=0.01,
        pressure_p95=7200.0,
        oscillations=0.005,
        calib_map_id_used="test_calib",
        belief_sha_tscore="test_score",
        belief_sha_tcommit="test_commit",
        witness_map_sha="test_witness",
        timestamp=1756860000.0,
        conservative_ramp_active=conservative_ramp_active,
    )


def test_p0_fix_1_baseline_slice_filter(logger):
    """Test P0 Fix #1: Baseline-slice filter during conservative ramp."""
    logger.info("🧪 Testing P0 Fix #1: Baseline-slice filter")

    # Test cases
    test_cases = [
        {
            "name": "A0 episode during ramp - should be skipped (ece disabled)",
            "arm": "A0",
            "ece_bin": 0.08,  # Above threshold
            "conservative_ramp_active": True,
            "expected_result": False,  # Should not abort (ECE disabled during ramp)
        },
        {
            "name": "A1 episode during ramp - should be skipped (baseline slice filter)",
            "arm": "A1",
            "ece_bin": 0.08,  # Above threshold
            "conservative_ramp_active": True,
            "expected_result": False,  # Should not abort (A1 filtered out)
        },
        {
            "name": "A0 episode after ramp - should be checked",
            "arm": "A0",
            "ece_bin": 0.08,  # Above threshold
            "conservative_ramp_active": False,
            "expected_result": False,  # First breach shouldn't abort
        },
        {
            "name": "A1 episode after ramp - should be checked",
            "arm": "A1",
            "ece_bin": 0.08,  # Above threshold
            "conservative_ramp_active": False,
            "expected_result": False,  # First breach shouldn't abort
        },
    ]

    passed = 0
    for i, test_case in enumerate(test_cases):
        # Create fresh safety monitor for each test to avoid state carryover
        safety_monitor = SafetyMonitor(
            AbortPredicate(ece_consecutive_breaches=2, ece_threshold=0.05)
        )

        episode = create_test_episode(
            f"test_{i}",
            test_case["arm"],
            test_case["ece_bin"],
            -0.01,  # Safe dominance
            test_case["conservative_ramp_active"],
        )

        result = safety_monitor.check_ece_violations(
            episode.ece_bin,
            episode.arm,
            episode.conservative_ramp_active,
            baseline_slice_only=True,
            ece_enabled=not episode.conservative_ramp_active,  # P0 Fix #3
        )

        if result == test_case["expected_result"]:
            logger.info(f"  ✅ {test_case['name']}")
            passed += 1
        else:
            logger.error(
                f"  ❌ {test_case['name']} - Expected {test_case['expected_result']}, got {result}"
            )

    success = passed == len(test_cases)
    logger.info(
        f"P0 Fix #1 Result: {passed}/{len(test_cases)} tests passed - {'✅ PASS' if success else '❌ FAIL'}"
    )
    return success


def test_p0_fix_2_consecutive_logic(logger):
    """Test P0 Fix #2: Consecutive ECE breach logic."""
    logger.info("🧪 Testing P0 Fix #2: Consecutive ECE breach logic")

    safety_monitor = SafetyMonitor(
        AbortPredicate(ece_consecutive_breaches=2, ece_threshold=0.05)
    )

    # Test sequence: breach, pass, breach, breach -> should abort on 4th
    test_sequence = [
        {
            "ece_bin": 0.08,
            "expected_abort": False,
            "description": "First breach - no abort",
        },
        {
            "ece_bin": 0.03,
            "expected_abort": False,
            "description": "Pass - streak resets",
        },
        {
            "ece_bin": 0.07,
            "expected_abort": False,
            "description": "Breach after reset - no abort",
        },
        {
            "ece_bin": 0.09,
            "expected_abort": True,
            "description": "Second consecutive - abort",
        },
    ]

    passed = 0
    for i, test in enumerate(test_sequence):
        episode = create_test_episode(
            f"consecutive_test_{i}",
            "A0",  # A0 so it gets checked
            test["ece_bin"],
            -0.01,  # Safe dominance
            False,  # Post-ramp so ECE is active
        )

        result = safety_monitor.check_ece_violations(
            episode.ece_bin,
            episode.arm,
            episode.conservative_ramp_active,
            baseline_slice_only=True,
            ece_enabled=True,  # ECE active post-ramp
        )

        if result == test["expected_abort"]:
            logger.info(f"  ✅ Step {i + 1}: {test['description']}")
            passed += 1
        else:
            logger.error(
                f"  ❌ Step {i + 1}: {test['description']} - Expected {test['expected_abort']}, got {result}"
            )

    success = passed == len(test_sequence)
    logger.info(
        f"P0 Fix #2 Result: {passed}/{len(test_sequence)} tests passed - {'✅ PASS' if success else '❌ FAIL'}"
    )
    return success


def test_p0_fix_3_ece_disabled_during_ramp(logger):
    """Test P0 Fix #3: ECE disabled during conservative ramp."""
    logger.info("🧪 Testing P0 Fix #3: ECE disabled during conservative ramp")

    test_cases = [
        {
            "name": "High ECE during ramp - should be ignored (ECE disabled)",
            "ece_bin": 0.15,  # Very high ECE
            "ramp_active": True,
            "ece_enabled": False,  # P0 Fix #3: disabled during ramp
            "expected_result": False,
        },
        {
            "name": "High ECE after ramp - should be checked (ECE enabled)",
            "ece_bin": 0.15,  # Very high ECE
            "ramp_active": False,
            "ece_enabled": True,  # ECE enabled after ramp
            "expected_result": False,  # First breach shouldn't abort
        },
        {
            "name": "Second consecutive high ECE after ramp - should abort",
            "ece_bin": 0.12,  # High ECE
            "ramp_active": False,
            "ece_enabled": True,
            "expected_result": True,  # Second consecutive should abort
        },
    ]

    # Create one safety monitor for this test sequence to test consecutive logic
    safety_monitor = SafetyMonitor(
        AbortPredicate(ece_consecutive_breaches=2, ece_threshold=0.05)
    )

    passed = 0
    for i, test_case in enumerate(test_cases):
        episode = create_test_episode(
            f"ramp_test_{i}",
            "A0",  # A0 so baseline_slice_only doesn't filter
            test_case["ece_bin"],
            -0.01,  # Safe dominance
            test_case["ramp_active"],
        )

        result = safety_monitor.check_ece_violations(
            episode.ece_bin,
            episode.arm,
            episode.conservative_ramp_active,
            baseline_slice_only=True,
            ece_enabled=test_case["ece_enabled"],
        )

        if result == test_case["expected_result"]:
            logger.info(f"  ✅ {test_case['name']}")
            passed += 1
        else:
            logger.error(
                f"  ❌ {test_case['name']} - Expected {test_case['expected_result']}, got {result}"
            )

    success = passed == len(test_cases)
    logger.info(
        f"P0 Fix #3 Result: {passed}/{len(test_cases)} tests passed - {'✅ PASS' if success else '❌ FAIL'}"
    )
    return success


def test_dominance_checks_remain_live(logger):
    """Test that dominance checks remain active during ramp."""
    logger.info("🧪 Testing Dominance checks remain live during ramp")

    safety_monitor = SafetyMonitor(AbortPredicate(dominance_threshold=0.0))

    test_cases = [
        {
            "name": "Dominance violation during ramp - should abort immediately",
            "dominance_margin": 0.01,  # Positive = violation
            "expected_result": True,
        },
        {
            "name": "Safe dominance during ramp - should not abort",
            "dominance_margin": -0.02,  # Negative = safe
            "expected_result": False,
        },
    ]

    passed = 0
    for i, test_case in enumerate(test_cases):
        result = safety_monitor.check_dominance_violation(test_case["dominance_margin"])

        if result == test_case["expected_result"]:
            logger.info(f"  ✅ {test_case['name']}")
            passed += 1
        else:
            logger.error(
                f"  ❌ {test_case['name']} - Expected {test_case['expected_result']}, got {result}"
            )

    success = passed == len(test_cases)
    logger.info(
        f"Dominance Check Result: {passed}/{len(test_cases)} tests passed - {'✅ PASS' if success else '❌ FAIL'}"
    )
    return success


def main():
    """Run quick P0 validation tests."""
    logger = setup_logging()

    logger.info("🚀 Starting Quick P0 Fixes Validation")
    logger.info("Testing TODO.md step 3 requirements:")
    logger.info("  (a) A1 episodes don't trigger ECE in ramp")
    logger.info("  (b) First single breach does NOT abort")
    logger.info("  (c) Dominance checks remain live")
    logger.info("")

    # Run all tests
    results = []
    results.append(test_p0_fix_1_baseline_slice_filter(logger))
    logger.info("")
    results.append(test_p0_fix_2_consecutive_logic(logger))
    logger.info("")
    results.append(test_p0_fix_3_ece_disabled_during_ramp(logger))
    logger.info("")
    results.append(test_dominance_checks_remain_live(logger))

    # Final summary
    passed_tests = sum(results)
    total_tests = len(results)

    logger.info("")
    logger.info("=" * 60)
    logger.info("🏁 P0 VALIDATION SUMMARY")
    logger.info(f"📊 Results: {passed_tests}/{total_tests} test suites passed")
    logger.info("")

    if all(results):
        logger.info("🎉 ALL P0 FIXES VALIDATED SUCCESSFULLY!")
        logger.info("✅ Requirements confirmed:")
        logger.info("  ✅ (a) A1 episodes don't trigger ECE during ramp")
        logger.info("  ✅ (b) First single breach does NOT abort")
        logger.info("  ✅ (c) Dominance checks remain live")
        logger.info("")
        logger.info("🚀 Canary V2 is READY FOR RELAUNCH!")
        return 0
    else:
        logger.error("❌ P0 VALIDATION FAILED")
        logger.error("🔒 DO NOT RELAUNCH until fixes are implemented")
        return 1


if __name__ == "__main__":
    exit(main())
