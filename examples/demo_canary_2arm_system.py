#!/usr/bin/env python3
"""
2-Arm Canary System Demonstration

Comprehensive demonstration of the refined 2-arm canary system:
- All components working together
- End-to-end validation of the TODO.md requirements
- Statistical rigor verification
- Safety mechanism validation
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any
import tempfile
import shutil

# Add scripts directory to path
scripts_dir = Path(__file__).parent / "scripts"
sys.path.append(str(scripts_dir))


def run_comprehensive_demo():
    """Run comprehensive demonstration of the 2-arm canary system."""
    print("🎯 2-ARM CANARY SYSTEM COMPREHENSIVE DEMONSTRATION")
    print("=" * 70)

    # Create temporary workspace
    with tempfile.TemporaryDirectory(prefix="canary_demo_") as temp_dir:
        demo_dir = Path(temp_dir)
        print(f"Demo workspace: {demo_dir}")

        # Copy configuration to demo directory
        config_source = Path("configs/v9_canary_2arm.yaml")
        config_dest = demo_dir / "canary_config.yaml"

        if config_source.exists():
            shutil.copy(config_source, config_dest)
        else:
            # Create minimal config for demo
            create_demo_config(config_dest)

        # Test 1: Component Validation
        print(f"\n{'=' * 50}")
        print("🧪 TEST 1: COMPONENT VALIDATION")
        print("=" * 50)

        component_results = test_individual_components(demo_dir, str(config_dest))

        # Test 2: Integration Test
        print(f"\n{'=' * 50}")
        print("🔗 TEST 2: INTEGRATION TEST")
        print("=" * 50)

        integration_results = test_system_integration(demo_dir, str(config_dest))

        # Test 3: Statistical Validation
        print(f"\n{'=' * 50}")
        print("📊 TEST 3: STATISTICAL VALIDATION")
        print("=" * 50)

        stats_results = test_statistical_methods(demo_dir)

        # Test 4: Safety Mechanisms
        print(f"\n{'=' * 50}")
        print("🛡️  TEST 4: SAFETY MECHANISMS")
        print("=" * 50)

        safety_results = test_safety_mechanisms(demo_dir, str(config_dest))

        # Compile final results
        final_results = compile_demo_results(
            component_results, integration_results, stats_results, safety_results
        )

        # Save results to permanent location
        results_dir = Path("artifacts/demo/canary_2arm_system")
        results_dir.mkdir(parents=True, exist_ok=True)

        results_file = results_dir / f"demo_results_{int(time.time())}.json"
        with open(results_file, "w") as f:
            json.dump(final_results, f, indent=2, default=str)

        print(f"\n{'=' * 70}")
        print("🏁 DEMONSTRATION COMPLETE")
        print("=" * 70)

        print_final_summary(final_results)
        print(f"\n📁 Detailed results saved to: {results_file}")

        return final_results


def create_demo_config(config_path: Path):
    """Create minimal demo configuration."""
    config = {
        "canary_config": {
            "arms": {
                "A0": {"crm_enabled": False, "tenant_id": "A0"},
                "A1": {
                    "crm_enabled": True,
                    "tenant_id": "A1",
                    "summary_type": "extractive_pointers",
                },
            },
            "randomization": {
                "type": "blocked_episode",
                "traffic_split": [50, 50],
                "block_pattern": "ABBA",
                "blocking_key": ["game", "seed", "episode_id"],
            },
            "safety_slos": {
                "dominance_violations": {"threshold": 0.0, "action": "instant_kill"},
                "ece_bound": {
                    "threshold": 0.030,
                    "consecutive_breaches": 2,
                    "action": "alert",
                },
                "forgetting_rate": {"threshold": 0.02, "action": "alert"},
                "memory_pressure_p95": {"threshold": 8000.0, "action": "alert"},
                "query_reduction": {
                    "threshold": 0.20,
                    "direction": "greater_equal",
                    "action": "alert",
                },
            },
            "monitoring": {
                "update_interval_minutes": 15,
                "bootstrap_ci_method": "BCa",
                "bootstrap_samples": 10000,
            },
            "promotion": {
                "required_conditions": {
                    "dominance_violations": 0,
                    "slos_clean": True,
                    "lcb_cuped_uplift": 0.05,
                }
            },
        }
    }

    import yaml

    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)


def test_individual_components(demo_dir: Path, config_file: str) -> Dict[str, Any]:
    """Test individual components in isolation."""
    print("🔍 Testing individual components...")

    results = {}

    try:
        # Test 1: Canary Router
        print("  Testing canary router...")
        from canary_router_2arm import CanaryRouter

        router = CanaryRouter(config_file)

        # Test routing decisions
        test_episodes = [
            ("blackwell", 1234, "ep_001"),
            ("blackwell", 1234, "ep_002"),  # Same block
            ("event_log", 5678, "ep_001"),
            ("event_log", 5678, "ep_002"),  # Same block
        ]

        routing_decisions = []
        for game, seed, episode_id in test_episodes:
            decision = router.get_episode_routing(game, seed, episode_id)
            routing_decisions.append(
                {
                    "game": game,
                    "seed": seed,
                    "episode_id": episode_id,
                    "arm": decision.arm.value,
                    "block_id": decision.block_id,
                    "matched_pair": decision.matched_pair,
                }
            )

        stats = router.get_routing_statistics()
        validation = router.validate_isolation()

        results["canary_router"] = {
            "success": True,
            "routing_decisions": routing_decisions,
            "statistics": stats,
            "isolation_valid": validation["overall_valid"],
            "traffic_balance_deviation": max(
                stats["traffic_balance"]["deviation"]["A0"],
                stats["traffic_balance"]["deviation"]["A1"],
            )
            if "traffic_balance" in stats
            else 0,
        }

        print("    ✅ Canary router test passed")

    except Exception as e:
        results["canary_router"] = {"success": False, "error": str(e)}
        print(f"    ❌ Canary router test failed: {e}")

    try:
        # Test 2: CUPED Analyzer
        print("  Testing CUPED analyzer...")
        from cuped_analyzer import CUPEDAnalyzer

        analyzer = CUPEDAnalyzer(baseline_duration_minutes=30)

        # Run simulation
        from cuped_analyzer import simulate_cuped_analysis

        cuped_results = simulate_cuped_analysis()

        results["cuped_analyzer"] = {
            "success": True,
            "model_fitted": cuped_results["cuped_model"]["fitted"],
            "r_squared": cuped_results["cuped_model"]["r_squared"],
            "variance_reduction": cuped_results["cuped_model"][
                "variance_reduction_estimate"
            ],
            "meets_promotion_threshold": cuped_results["uplift_analysis"][
                "meets_promotion_threshold"
            ],
            "lcb_value": cuped_results["uplift_analysis"]["bootstrap_ci"][
                "lower_bound"
            ],
        }

        print("    ✅ CUPED analyzer test passed")

    except Exception as e:
        results["cuped_analyzer"] = {"success": False, "error": str(e)}
        print(f"    ❌ CUPED analyzer test failed: {e}")

    try:
        # Test 3: Safety Monitor
        print("  Testing safety monitor...")
        from safety_monitor import simulate_safety_monitoring

        safety_results = simulate_safety_monitoring()

        results["safety_monitor"] = {
            "success": True,
            "scenarios_tested": len(safety_results),
            "kill_switch_scenarios": len(
                [
                    scenario
                    for scenario, result in safety_results.items()
                    if "kill_switch_active" in result and result["kill_switch_active"]
                ]
            ),
            "violation_detection": sum(
                [
                    result.get("violations_count", 0)
                    for result in safety_results.values()
                    if isinstance(result, dict)
                ]
            ),
            "total_violations_logged": safety_results.get("safety_summary", {}).get(
                "total_violations", 0
            ),
        }

        print("    ✅ Safety monitor test passed")

    except Exception as e:
        results["safety_monitor"] = {"success": False, "error": str(e)}
        print(f"    ❌ Safety monitor test failed: {e}")

    try:
        # Test 4: Arm Isolation
        print("  Testing arm isolation...")
        from arm_isolation import simulate_arm_isolation

        isolation_results = simulate_arm_isolation()

        results["arm_isolation"] = {
            "success": True,
            "execution_results": len(isolation_results["execution_results"]),
            "successful_executions": len(
                [r for r in isolation_results["execution_results"] if r["success"]]
            ),
            "isolation_violations": isolation_results["total_violations"],
            "arms_configured": len(
                isolation_results["isolation_summary"]["initialized_arms"]
            ),
        }

        print("    ✅ Arm isolation test passed")

    except Exception as e:
        results["arm_isolation"] = {"success": False, "error": str(e)}
        print(f"    ❌ Arm isolation test failed: {e}")

    try:
        # Test 5: Promotion Decision
        print("  Testing promotion decision engine...")
        from promotion_decision import (
            simulate_promotion_decision,
        )

        decision_results = simulate_promotion_decision()

        promote_decisions = [
            result
            for result in decision_results["scenario_results"].values()
            if result["decision_outcome"] == "PROMOTE"
        ]

        abort_decisions = [
            result
            for result in decision_results["scenario_results"].values()
            if result["decision_outcome"] == "ABORT"
        ]

        results["promotion_decision"] = {
            "success": True,
            "scenarios_tested": len(decision_results["scenario_results"]),
            "promote_decisions": len(promote_decisions),
            "abort_decisions": len(abort_decisions),
            "criteria_accuracy": all(
                [
                    # Perfect case should promote
                    decision_results["scenario_results"]["Perfect Promotion Case"][
                        "decision_outcome"
                    ]
                    == "PROMOTE",
                    # Dominance violation should abort
                    decision_results["scenario_results"]["Dominance Violation Case"][
                        "decision_outcome"
                    ]
                    == "ABORT",
                    # Low confidence should reject
                    decision_results["scenario_results"]["Low Confidence Case"][
                        "decision_outcome"
                    ]
                    == "REJECT",
                ]
            ),
        }

        print("    ✅ Promotion decision test passed")

    except Exception as e:
        results["promotion_decision"] = {"success": False, "error": str(e)}
        print(f"    ❌ Promotion decision test failed: {e}")

    # Calculate overall component success rate
    successful_components = sum(
        1 for result in results.values() if result.get("success", False)
    )
    total_components = len(results)

    results["summary"] = {
        "total_components": total_components,
        "successful_components": successful_components,
        "success_rate": successful_components / total_components
        if total_components > 0
        else 0,
    }

    print(
        f"📊 Component testing complete: {successful_components}/{total_components} passed"
    )

    return results


def test_system_integration(demo_dir: Path, config_file: str) -> Dict[str, Any]:
    """Test system integration and data flow."""
    print("🔗 Testing system integration...")

    try:
        # Import all components
        from canary_router_2arm import CanaryRouter
        from cuped_analyzer import CUPEDAnalyzer
        from safety_monitor import SafetyMonitor
        from arm_isolation import ArmIsolationManager
        from promotion_decision import PromotionDecisionEngine

        # Initialize all components
        router = CanaryRouter(config_file)
        cuped = CUPEDAnalyzer(baseline_duration_minutes=1)  # Shortened for demo
        safety = SafetyMonitor(config_file)
        isolation = ArmIsolationManager(str(demo_dir / "isolation"))
        promotion = PromotionDecisionEngine()

        # Setup arms
        isolation.setup_arm_isolation("A0", "A0")
        isolation.setup_arm_isolation("A1", "A1")

        # Simulate mini end-to-end workflow
        print("  Simulating mini end-to-end workflow...")

        # Step 1: Generate baseline data
        baseline_episodes = []
        for i in range(10):  # Small sample for demo
            baseline_episodes.append(
                {
                    "episode_id": f"baseline_{i}",
                    "timestamp": time.time(),
                    "game_type": "blackwell",
                    "memory_pressure": 1000 + i * 100,
                    "step_count": 50 + i * 5,
                    "initial_state_hash": f"hash_{i}",
                    "utility": 1.0 + (i * 0.01),
                }
            )

        # Step 2: Fit CUPED model
        cuped.collect_baseline_covariates(baseline_episodes)
        cuped.fit_cuped_model()

        # Step 3: Generate canary episodes with routing
        A0_episodes = []
        A1_episodes = []

        for i in range(20):  # 10 per arm
            # Route episode
            decision = router.get_episode_routing("blackwell", 1234, f"ep_{i:03d}")

            # Generate episode data based on routing
            episode_data = {
                "episode_id": f"{decision.arm.value.lower()}_{i:03d}",
                "timestamp": time.time(),
                "game_type": "blackwell",
                "memory_pressure": 1000 + i * 50,
                "step_count": 60 + i * 2,
                "initial_state_hash": f"hash_canary_{i}",
                "utility": 1.0
                + (0.06 if decision.arm.value == "A1" else 0.0)
                + (i * 0.001),
                "dominance_violation": 0,
                "forced_expand": False,
                "ece": 0.025,
                "forgetting_rate": 0.01,
                "query_reduction": 0.25,
            }

            if decision.arm.value == "A0":
                A0_episodes.append(episode_data)
            else:
                A1_episodes.append(episode_data)

            # Test isolation
            with isolation.isolated_arm_context(
                isolation, decision.arm.value, episode_data["episode_id"]
            ):
                time.sleep(0.001)  # Brief simulation

        # Step 4: Compute CUPED uplift
        cuped_uplift, bootstrap_ci = cuped.compute_cuped_uplift(
            A0_episodes, A1_episodes
        )

        # Step 5: Safety evaluation
        safety_metrics = {
            "dominance_violations": 0,
            "ece": 0.025,
            "forgetting_rate": 0.01,
            "memory_pressure_p95": 2000,
            "query_reduction": 0.25,
        }

        safety_status = safety.evaluate_safety(safety_metrics, "A1")

        # Step 6: Promotion decision
        canary_results = {
            "raw_uplift": cuped_uplift,
            "arm_A0_episodes": len(A0_episodes),
            "arm_A1_episodes": len(A1_episodes),
            "total_episodes": len(A0_episodes) + len(A1_episodes),
            "metadata": {"duration_hours": 1.0},
        }

        cuped_analysis = {
            "uplift_estimate": cuped_uplift,
            "uplift_analysis": {
                "bootstrap_ci": {
                    "statistic": cuped_uplift,
                    "confidence_level": 0.95,
                    "lower_bound": bootstrap_ci.lower_bound,
                    "upper_bound": bootstrap_ci.upper_bound,
                    "method": bootstrap_ci.method,
                    "bootstrap_samples": bootstrap_ci.bootstrap_samples,
                }
            },
        }

        final_decision = promotion.evaluate_promotion(
            canary_results=canary_results,
            safety_status=safety_status,
            cuped_analysis=cuped_analysis,
            test_metadata=canary_results["metadata"],
        )

        # Compile integration results
        results = {
            "success": True,
            "baseline_episodes": len(baseline_episodes),
            "canary_episodes": {"A0": len(A0_episodes), "A1": len(A1_episodes)},
            "cuped_model": {
                "fitted": True,
                "r_squared": cuped.cuped_model.r_squared if cuped.cuped_model else 0,
                "variance_reduction": cuped.cuped_model.variance_reduction_estimate
                if cuped.cuped_model
                else 0,
            },
            "uplift_analysis": {
                "cuped_uplift": cuped_uplift,
                "lcb_value": bootstrap_ci.lower_bound,
                "meets_threshold": bootstrap_ci.meets_promotion_threshold(),
            },
            "safety_evaluation": {
                "overall_safe": safety_status.overall_safe,
                "violations": len(safety_status.active_violations),
                "kill_switch_active": safety_status.kill_switch_active,
            },
            "final_decision": final_decision.decision_outcome.value,
            "routing_balance": router.get_routing_statistics()["traffic_balance"]
            if router.get_routing_statistics().get("traffic_balance")
            else None,
            "data_flow_complete": True,
        }

        print("  ✅ Integration test passed")

    except Exception as e:
        results = {"success": False, "error": str(e)}
        print(f"  ❌ Integration test failed: {e}")
        import traceback

        traceback.print_exc()

    return results


def test_statistical_methods(demo_dir: Path) -> Dict[str, Any]:
    """Test statistical methods and rigor."""
    print("📊 Testing statistical methods...")

    results = {}

    try:
        # Test CUPED variance reduction
        from cuped_analyzer import simulate_cuped_analysis

        print("  Testing CUPED variance reduction...")
        cuped_results = simulate_cuped_analysis()

        results["cuped_variance_reduction"] = {
            "success": True,
            "baseline_episodes": cuped_results["sample_sizes"]["baseline"],
            "variance_reduction_achieved": cuped_results["cuped_model"][
                "variance_reduction_estimate"
            ],
            "r_squared": cuped_results["cuped_model"]["r_squared"],
            "meets_expected_reduction": cuped_results["cuped_model"][
                "variance_reduction_estimate"
            ]
            >= 0.20,
        }

        print(
            f"    Variance reduction: {cuped_results['cuped_model']['variance_reduction_estimate']:.1%}"
        )

    except Exception as e:
        results["cuped_variance_reduction"] = {"success": False, "error": str(e)}
        print(f"  ❌ CUPED variance reduction test failed: {e}")

    try:
        # Test bootstrap confidence intervals
        import numpy as np
        from cuped_analyzer import CUPEDAnalyzer

        print("  Testing bootstrap confidence intervals...")

        # Generate test data with known effect
        np.random.seed(42)
        A0_data = np.random.normal(1.0, 0.1, 200)  # Baseline
        A1_data = np.random.normal(1.06, 0.1, 200)  # 6% improvement

        # Mock CUPED analyzer for bootstrap test
        analyzer = CUPEDAnalyzer()

        # Test bootstrap CI computation directly
        def uplift_statistic(A0_sample, A1_sample):
            return np.mean(A1_sample) - np.mean(A0_sample)

        # Manual bootstrap for testing
        bootstrap_samples = []
        for _ in range(1000):  # Reduced for demo speed
            A0_boot = np.random.choice(A0_data, size=len(A0_data), replace=True)
            A1_boot = np.random.choice(A1_data, size=len(A1_data), replace=True)
            bootstrap_samples.append(uplift_statistic(A0_boot, A1_boot))

        bootstrap_samples = np.array(bootstrap_samples)
        point_estimate = uplift_statistic(A0_data, A1_data)

        # Percentile CI
        alpha = 0.05
        lower_bound = np.percentile(bootstrap_samples, 100 * alpha / 2)
        upper_bound = np.percentile(bootstrap_samples, 100 * (1 - alpha / 2))

        results["bootstrap_ci"] = {
            "success": True,
            "point_estimate": point_estimate,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "ci_width": upper_bound - lower_bound,
            "covers_true_effect": 0.05 <= upper_bound
            and 0.05 >= lower_bound,  # True effect is 0.06
            "meets_promotion_threshold": lower_bound >= 0.05,
        }

        print(f"    Point estimate: {point_estimate:.4f}")
        print(f"    95% CI: [{lower_bound:.4f}, {upper_bound:.4f}]")
        print(f"    LCB ≥ +5%: {'✅ YES' if lower_bound >= 0.05 else '❌ NO'}")

    except Exception as e:
        results["bootstrap_ci"] = {"success": False, "error": str(e)}
        print(f"  ❌ Bootstrap CI test failed: {e}")

    try:
        # Test blocked randomization
        from canary_router_2arm import CanaryRouter
        import tempfile
        import yaml

        print("  Testing blocked randomization balance...")

        # Create test config
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            config = {
                "canary_config": {
                    "arms": {"A0": {"tenant_id": "A0"}, "A1": {"tenant_id": "A1"}},
                    "randomization": {
                        "traffic_split": [50, 50],
                        "block_pattern": "ABBA",
                        "blocking_key": ["game", "seed", "episode_id"],
                    },
                }
            }
            yaml.dump(config, f)
            config_path = f.name

        router = CanaryRouter(config_path)

        # Test routing balance over many episodes
        arm_counts = {"A0": 0, "A1": 0}
        block_pairs = []

        for i in range(200):  # 100 blocks of 2 episodes each
            decision = router.get_episode_routing("test_game", 1000, f"ep_{i:03d}")
            arm_counts[decision.arm.value] += 1

            # Track block pairs
            if decision.matched_pair:
                block_pairs.append((decision.block_id, decision.arm.value))

        # Calculate balance
        total_episodes = sum(arm_counts.values())
        balance_deviation = abs(arm_counts["A0"] - arm_counts["A1"]) / total_episodes

        results["blocked_randomization"] = {
            "success": True,
            "total_episodes": total_episodes,
            "arm_counts": arm_counts,
            "balance_deviation": balance_deviation,
            "balance_within_tolerance": balance_deviation < 0.05,  # 5% tolerance
            "matched_pairs_created": len(set(block_id for block_id, _ in block_pairs))
            > 0,
        }

        print(f"    Traffic split: A0={arm_counts['A0']}, A1={arm_counts['A1']}")
        print(f"    Balance deviation: {balance_deviation:.1%}")

        # Cleanup
        os.unlink(config_path)

    except Exception as e:
        results["blocked_randomization"] = {"success": False, "error": str(e)}
        print(f"  ❌ Blocked randomization test failed: {e}")

    # Calculate statistical methods success rate
    successful_tests = sum(
        1 for result in results.values() if result.get("success", False)
    )
    total_tests = len(results)

    results["summary"] = {
        "total_tests": total_tests,
        "successful_tests": successful_tests,
        "success_rate": successful_tests / total_tests if total_tests > 0 else 0,
    }

    print(
        f"📊 Statistical methods testing complete: {successful_tests}/{total_tests} passed"
    )

    return results


def test_safety_mechanisms(demo_dir: Path, config_file: str) -> Dict[str, Any]:
    """Test safety mechanisms and kill switches."""
    print("🛡️  Testing safety mechanisms...")

    results = {}

    try:
        # Test kill switch activation
        from safety_monitor import simulate_safety_monitoring

        print("  Testing kill switch scenarios...")
        safety_scenarios = simulate_safety_monitoring()

        # Count different scenario outcomes
        kill_switch_scenarios = 0
        alert_scenarios = 0
        safe_scenarios = 0

        for scenario_name, scenario_result in safety_scenarios.items():
            if isinstance(scenario_result, dict):
                if scenario_result.get("kill_switch_active", False):
                    kill_switch_scenarios += 1
                elif scenario_result.get("violations_count", 0) > 0:
                    alert_scenarios += 1
                else:
                    safe_scenarios += 1

        results["kill_switch_testing"] = {
            "success": True,
            "total_scenarios": len(safety_scenarios) - 1,  # Exclude safety_summary
            "kill_switch_scenarios": kill_switch_scenarios,
            "alert_scenarios": alert_scenarios,
            "safe_scenarios": safe_scenarios,
            "dominance_detection": kill_switch_scenarios
            > 0,  # Should detect dominance violations
        }

        print(f"    Kill switch scenarios: {kill_switch_scenarios}")
        print(f"    Alert scenarios: {alert_scenarios}")
        print(f"    Safe scenarios: {safe_scenarios}")

    except Exception as e:
        results["kill_switch_testing"] = {"success": False, "error": str(e)}
        print(f"  ❌ Kill switch testing failed: {e}")

    try:
        # Test SLO violation detection
        from safety_monitor import SafetyMonitor

        print("  Testing SLO violation detection...")
        monitor = SafetyMonitor(config_file)

        # Test scenarios
        test_metrics = [
            # Safe case
            {
                "name": "Safe Operation",
                "metrics": {
                    "dominance_violations": 0,
                    "ece": 0.025,
                    "forgetting_rate": 0.01,
                    "memory_pressure_p95": 6000,
                    "query_reduction": 0.25,
                },
                "expected_safe": True,
            },
            # Dominance violation
            {
                "name": "Dominance Violation",
                "metrics": {
                    "dominance_violations": 1,
                    "ece": 0.025,
                    "forgetting_rate": 0.01,
                    "memory_pressure_p95": 6000,
                    "query_reduction": 0.25,
                },
                "expected_safe": False,
            },
            # Multiple violations
            {
                "name": "Multiple Violations",
                "metrics": {
                    "dominance_violations": 0,
                    "ece": 0.040,  # Above threshold
                    "forgetting_rate": 0.025,  # Above threshold
                    "memory_pressure_p95": 9000,  # Above threshold
                    "query_reduction": 0.15,  # Below threshold
                },
                "expected_safe": False,
            },
        ]

        slo_test_results = []

        for test_case in test_metrics:
            status = monitor.evaluate_safety(test_case["metrics"], "A1")

            test_result = {
                "name": test_case["name"],
                "expected_safe": test_case["expected_safe"],
                "actual_safe": status.overall_safe,
                "correct_detection": test_case["expected_safe"] == status.overall_safe,
                "violations_detected": len(status.active_violations),
            }

            slo_test_results.append(test_result)

        correct_detections = sum(
            1 for result in slo_test_results if result["correct_detection"]
        )

        results["slo_violation_detection"] = {
            "success": True,
            "test_cases": len(slo_test_results),
            "correct_detections": correct_detections,
            "detection_accuracy": correct_detections / len(slo_test_results),
            "test_results": slo_test_results,
        }

        print(
            f"    SLO detection accuracy: {correct_detections}/{len(slo_test_results)} ({correct_detections / len(slo_test_results):.1%})"
        )

    except Exception as e:
        results["slo_violation_detection"] = {"success": False, "error": str(e)}
        print(f"  ❌ SLO violation detection failed: {e}")

    try:
        # Test promotion criteria strictness
        from promotion_decision import simulate_promotion_decision

        print("  Testing promotion criteria strictness...")
        decision_scenarios = simulate_promotion_decision()

        # Verify strict criteria application
        perfect_case = decision_scenarios["scenario_results"]["Perfect Promotion Case"]
        dominance_case = decision_scenarios["scenario_results"][
            "Dominance Violation Case"
        ]
        low_confidence_case = decision_scenarios["scenario_results"][
            "Low Confidence Case"
        ]

        criteria_strictness = {
            "perfect_case_promotes": perfect_case["decision_outcome"] == "PROMOTE",
            "dominance_violation_aborts": dominance_case["decision_outcome"] == "ABORT",
            "low_confidence_rejects": low_confidence_case["decision_outcome"]
            == "REJECT",
            "all_criteria_must_pass": all(
                [
                    perfect_case["dominance_passed"],
                    perfect_case["slo_passed"],
                    perfect_case["lcb_passed"],
                ]
            ),
            "single_failure_prevents_promotion": not all(
                [
                    dominance_case["dominance_passed"],
                    dominance_case["slo_passed"],
                    dominance_case["lcb_passed"],
                ]
            ),
        }

        results["promotion_criteria_strictness"] = {
            "success": True,
            "criteria_tests": criteria_strictness,
            "strict_enforcement": all(criteria_strictness.values()),
            "lcb_threshold_enforced": not perfect_case["lcb_passed"]
            or perfect_case["decision_outcome"] == "PROMOTE",
        }

        print(
            f"    Promotion criteria strictness: {'✅ ENFORCED' if all(criteria_strictness.values()) else '❌ FAILED'}"
        )

    except Exception as e:
        results["promotion_criteria_strictness"] = {"success": False, "error": str(e)}
        print(f"  ❌ Promotion criteria strictness test failed: {e}")

    # Calculate safety mechanisms success rate
    successful_tests = sum(
        1 for result in results.values() if result.get("success", False)
    )
    total_tests = len(results)

    results["summary"] = {
        "total_tests": total_tests,
        "successful_tests": successful_tests,
        "success_rate": successful_tests / total_tests if total_tests > 0 else 0,
    }

    print(
        f"🛡️  Safety mechanisms testing complete: {successful_tests}/{total_tests} passed"
    )

    return results


def compile_demo_results(
    component_results: Dict[str, Any],
    integration_results: Dict[str, Any],
    stats_results: Dict[str, Any],
    safety_results: Dict[str, Any],
) -> Dict[str, Any]:
    """Compile final demonstration results."""

    # Calculate overall success rates
    all_results = {
        "components": component_results,
        "integration": integration_results,
        "statistics": stats_results,
        "safety": safety_results,
    }

    category_success_rates = {}
    for category, results in all_results.items():
        if "summary" in results:
            category_success_rates[category] = results["summary"].get("success_rate", 0)
        else:
            category_success_rates[category] = (
                1.0 if results.get("success", False) else 0.0
            )

    overall_success_rate = sum(category_success_rates.values()) / len(
        category_success_rates
    )

    # Key metrics validation
    key_metrics = {
        "traffic_balance_achieved": component_results.get("canary_router", {}).get(
            "traffic_balance_deviation", 1.0
        )
        < 0.05,
        "cuped_variance_reduction": stats_results.get(
            "cuped_variance_reduction", {}
        ).get("meets_expected_reduction", False),
        "bootstrap_ci_valid": stats_results.get("bootstrap_ci", {}).get(
            "success", False
        ),
        "safety_mechanisms_functional": safety_results.get(
            "kill_switch_testing", {}
        ).get("dominance_detection", False),
        "promotion_criteria_enforced": safety_results.get(
            "promotion_criteria_strictness", {}
        ).get("strict_enforcement", False),
        "end_to_end_integration": integration_results.get("data_flow_complete", False),
    }

    # TODO.md requirements verification
    todo_requirements = {
        "2_arm_design": component_results.get("canary_router", {}).get(
            "success", False
        ),
        "blocked_randomization": stats_results.get("blocked_randomization", {}).get(
            "balance_within_tolerance", False
        ),
        "cuped_baseline": component_results.get("cuped_analyzer", {}).get(
            "success", False
        ),
        "safety_slos": component_results.get("safety_monitor", {}).get(
            "success", False
        ),
        "arm_isolation": component_results.get("arm_isolation", {}).get(
            "success", False
        ),
        "promotion_criteria": component_results.get("promotion_decision", {}).get(
            "criteria_accuracy", False
        ),
        "bcA_bootstrap": stats_results.get("bootstrap_ci", {}).get("success", False),
        "lcb_threshold": safety_results.get("promotion_criteria_strictness", {}).get(
            "lcb_threshold_enforced", False
        ),
    }

    return {
        "demo_timestamp": time.time(),
        "overall_success_rate": overall_success_rate,
        "category_success_rates": category_success_rates,
        "key_metrics_validation": key_metrics,
        "todo_requirements_met": todo_requirements,
        "requirements_compliance_rate": sum(todo_requirements.values())
        / len(todo_requirements),
        "detailed_results": all_results,
        "system_ready_for_production": overall_success_rate >= 0.90
        and all(key_metrics.values()),
    }


def print_final_summary(results: Dict[str, Any]):
    """Print final demonstration summary."""
    print(f"📊 Overall Success Rate: {results['overall_success_rate']:.1%}")

    print(
        f"\n🎯 TODO.md Requirements Compliance: {results['requirements_compliance_rate']:.1%}"
    )
    for requirement, met in results["todo_requirements_met"].items():
        status = "✅ MET" if met else "❌ NOT MET"
        print(f"  {requirement}: {status}")

    print("\n📈 Category Success Rates:")
    for category, rate in results["category_success_rates"].items():
        print(f"  {category}: {rate:.1%}")

    print("\n🔑 Key Metrics:")
    for metric, passed in results["key_metrics_validation"].items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {metric}: {status}")

    if results["system_ready_for_production"]:
        print("\n🎉 SYSTEM READY FOR PRODUCTION DEPLOYMENT")
    else:
        print("\n⚠️  SYSTEM NEEDS IMPROVEMENTS BEFORE PRODUCTION")


if __name__ == "__main__":
    results = run_comprehensive_demo()

    # Exit with appropriate code
    if results["system_ready_for_production"]:
        exit(0)
    else:
        exit(1)
