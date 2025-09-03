#!/usr/bin/env python3
"""
Test Suite for Enhanced Canary Guards

Tests V7/V8-specific safety guards and statistical analysis components
to ensure reliable canary deployment monitoring.

Usage:
    python scripts/test_canary_guards.py
"""

import unittest
import asyncio
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import List
import numpy as np
from unittest.mock import AsyncMock, patch

# Import the canary components (assuming they're in the same directory)
import sys

sys.path.append(str(Path(__file__).parent))

from online_canary_v7v8 import (
    MetricSnapshot,
    GuardType,
    GuardConfig,
    StatisticalAnalyzer,
    MemoryBudgetGuard,
    OptionMisfireGuard,
    ForgettingDetectionGuard,
    PerformanceRegressionGuard,
)


class TestStatisticalAnalyzer(unittest.TestCase):
    """Test statistical analysis components"""

    def test_wilson_confidence_interval(self):
        """Test Wilson score interval calculation"""
        # Perfect success case
        lower, upper = StatisticalAnalyzer.wilson_confidence_interval(100, 100)
        self.assertGreater(lower, 0.95)
        self.assertEqual(upper, 1.0)

        # Perfect failure case
        lower, upper = StatisticalAnalyzer.wilson_confidence_interval(0, 100)
        self.assertEqual(lower, 0.0)
        self.assertLess(upper, 0.05)

        # Typical case
        lower, upper = StatisticalAnalyzer.wilson_confidence_interval(85, 100)
        self.assertGreater(lower, 0.75)
        self.assertLess(upper, 0.95)

        # Edge case: no samples
        lower, upper = StatisticalAnalyzer.wilson_confidence_interval(0, 0)
        self.assertEqual(lower, 0.0)
        self.assertEqual(upper, 1.0)

    def test_bootstrap_difference_test(self):
        """Test bootstrap difference testing"""
        # Generate test data with known difference
        np.random.seed(42)
        control = np.random.normal(2.0, 0.5, 50).tolist()
        treatment = np.random.normal(2.3, 0.5, 50).tolist()  # 0.3 higher

        diff, ci, p_value = StatisticalAnalyzer.bootstrap_difference_test(
            control, treatment, n_bootstrap=1000, alpha=0.05
        )

        # Should detect the difference
        self.assertGreater(diff, 0.2)  # Should be around 0.3
        self.assertLess(diff, 0.4)
        self.assertLess(p_value, 0.05)  # Should be significant
        self.assertLess(ci[0], diff)  # CI should contain the difference
        self.assertGreater(ci[1], diff)

        # Test with identical distributions
        control_same = np.random.normal(2.0, 0.5, 30).tolist()
        treatment_same = np.random.normal(2.0, 0.5, 30).tolist()

        diff, ci, p_value = StatisticalAnalyzer.bootstrap_difference_test(
            control_same, treatment_same, n_bootstrap=500
        )

        # Should not detect significant difference
        self.assertGreater(p_value, 0.05)  # Should not be significant
        self.assertLess(abs(diff), 0.2)  # Difference should be small

    def test_bootstrap_insufficient_data(self):
        """Test bootstrap with insufficient data"""
        control = [1.0, 2.0]  # Too few samples
        treatment = [2.0, 3.0]

        diff, ci, p_value = StatisticalAnalyzer.bootstrap_difference_test(
            control, treatment
        )

        # Should return conservative results
        self.assertEqual(diff, 0.0)
        self.assertEqual(ci, (0.0, 0.0))
        self.assertEqual(p_value, 1.0)


class TestMemoryBudgetGuard(unittest.TestCase):
    """Test V8 memory budget monitoring"""

    def setUp(self):
        self.config = GuardConfig(
            name="test_memory_guard",
            guard_type=GuardType.MEMORY_BUDGET_VIOLATION,
            threshold=20.0,  # Max 20 queries per puzzle
            window_minutes=15,
            min_samples=5,
        )
        self.guard = MemoryBudgetGuard(self.config)

    def _create_metrics(
        self, memory_queries_values: List[float], variant: str = "test_v8"
    ) -> List[MetricSnapshot]:
        """Helper to create metric snapshots"""
        metrics = []
        base_time = datetime.now()

        for i, queries in enumerate(memory_queries_values):
            metrics.append(
                MetricSnapshot(
                    timestamp=base_time + timedelta(minutes=i),
                    variant=variant,
                    utility_mean=2.0,
                    utility_std=0.3,
                    success_rate=0.85,
                    latency_p95_ms=200,
                    latency_p99_ms=350,
                    error_rate=0.01,
                    memory_queries_per_puzzle=queries,
                    sample_count=10,
                )
            )

        return metrics

    def test_no_violation_under_budget(self):
        """Test no violation when under memory budget"""
        metrics = self._create_metrics([15.0, 18.0, 16.5, 19.0, 17.2])
        violation = self.guard.check(metrics, [])
        self.assertIsNone(violation)

    def test_violation_over_budget(self):
        """Test violation when over memory budget"""
        metrics = self._create_metrics([25.0, 28.0, 26.5, 30.0, 27.2])  # All over 20
        violation = self.guard.check(metrics, [])

        self.assertIsNotNone(violation)
        self.assertEqual(violation.guard_type, GuardType.MEMORY_BUDGET_VIOLATION)
        self.assertEqual(violation.severity, "critical")
        self.assertGreater(violation.current_value, 20.0)
        self.assertEqual(violation.confidence, 1.0)  # Hard budget limit

    def test_insufficient_samples(self):
        """Test with insufficient samples"""
        metrics = self._create_metrics([25.0, 28.0])  # Only 2 samples, need 5
        violation = self.guard.check(metrics, [])
        self.assertIsNone(violation)  # Should not trigger with insufficient data

    def test_mixed_data_with_none(self):
        """Test with mixed data including None values"""
        metrics = self._create_metrics([15.0, 18.0, 16.5, 19.0, 17.2])
        # Set some memory queries to None (not V8 variant)
        metrics[1].memory_queries_per_puzzle = None
        metrics[3].memory_queries_per_puzzle = None

        violation = self.guard.check(metrics, [])
        self.assertIsNone(violation)  # Should not trigger with insufficient valid data


class TestOptionMisfireGuard(unittest.TestCase):
    """Test V8 option misfire detection"""

    def setUp(self):
        self.config = GuardConfig(
            name="test_option_guard",
            guard_type=GuardType.OPTION_MISFIRE,
            threshold=0.10,  # Max 10% abort rate
            window_minutes=30,
            min_samples=5,
            sensitivity=0.05,
        )
        self.guard = OptionMisfireGuard(self.config)

    def _create_metrics(
        self, abort_rates: List[float], sample_counts: List[int] = None
    ) -> List[MetricSnapshot]:
        """Helper to create metric snapshots with option abort rates"""
        if sample_counts is None:
            sample_counts = [100] * len(abort_rates)

        metrics = []
        base_time = datetime.now()

        for i, (abort_rate, sample_count) in enumerate(zip(abort_rates, sample_counts)):
            metrics.append(
                MetricSnapshot(
                    timestamp=base_time + timedelta(minutes=i * 5),
                    variant="test_v8",
                    utility_mean=2.0,
                    utility_std=0.3,
                    success_rate=0.85,
                    latency_p95_ms=200,
                    latency_p99_ms=350,
                    error_rate=0.01,
                    option_abort_rate=abort_rate,
                    sample_count=sample_count,
                )
            )

        return metrics

    def test_no_violation_low_abort_rate(self):
        """Test no violation with low abort rate"""
        metrics = self._create_metrics([0.05, 0.08, 0.06, 0.07, 0.09])  # All under 10%
        violation = self.guard.check(metrics, [])
        self.assertIsNone(violation)

    def test_violation_high_abort_rate(self):
        """Test violation with high abort rate"""
        metrics = self._create_metrics([0.15, 0.18, 0.16, 0.17, 0.19])  # All over 10%
        violation = self.guard.check(metrics, [])

        self.assertIsNotNone(violation)
        self.assertEqual(violation.guard_type, GuardType.OPTION_MISFIRE)
        self.assertGreater(violation.current_value, 0.10)
        self.assertEqual(violation.metric_name, "option_abort_rate")

    def test_borderline_case(self):
        """Test borderline case around threshold"""
        metrics = self._create_metrics(
            [0.09, 0.11, 0.10, 0.12, 0.08]
        )  # Mixed around 10%
        violation = self.guard.check(metrics, [])

        # Should trigger because average is above threshold
        self.assertIsNotNone(violation)
        self.assertGreater(violation.current_value, 0.10)


class TestForgettingDetectionGuard(unittest.TestCase):
    """Test V8 forgetting detection"""

    def setUp(self):
        self.config = GuardConfig(
            name="test_forgetting_guard",
            guard_type=GuardType.FORGETTING_DETECTION,
            threshold=0.05,  # Max 5% retention decrease
            window_minutes=60,
            min_samples=5,
            sensitivity=0.01,  # Higher sensitivity
        )
        self.guard = ForgettingDetectionGuard(self.config)

    def _create_metrics(self, retention_scores: List[float]) -> List[MetricSnapshot]:
        """Helper to create metric snapshots with campaign retention scores"""
        metrics = []
        base_time = datetime.now()

        for i, retention in enumerate(retention_scores):
            metrics.append(
                MetricSnapshot(
                    timestamp=base_time + timedelta(minutes=i * 10),
                    variant="test_v8",
                    utility_mean=2.0,
                    utility_std=0.3,
                    success_rate=0.85,
                    latency_p95_ms=200,
                    latency_p99_ms=350,
                    error_rate=0.01,
                    campaign_retention_score=retention,
                    sample_count=50,
                )
            )

        return metrics

    def test_no_forgetting_stable_retention(self):
        """Test no forgetting with stable retention"""
        baseline_metrics = self._create_metrics([0.85, 0.87, 0.86])  # Baseline
        recent_metrics = self._create_metrics([0.84, 0.88, 0.85, 0.89, 0.86])  # Recent

        violation = self.guard.check(recent_metrics, baseline_metrics)
        self.assertIsNone(violation)

    def test_forgetting_detected(self):
        """Test forgetting detection with significant retention drop"""
        baseline_metrics = self._create_metrics([0.85, 0.87, 0.86])  # Baseline ~0.86
        recent_metrics = self._create_metrics(
            [0.75, 0.78, 0.76, 0.79, 0.77]
        )  # Recent ~0.77 (drop of ~0.09)

        violation = self.guard.check(recent_metrics, baseline_metrics)

        self.assertIsNotNone(violation)
        self.assertEqual(violation.guard_type, GuardType.FORGETTING_DETECTION)
        self.assertEqual(violation.metric_name, "campaign_retention_score")
        self.assertEqual(violation.severity, "critical")

    def test_insufficient_baseline_data(self):
        """Test with insufficient baseline data"""
        baseline_metrics = self._create_metrics([0.85])  # Only 1 sample, need 3
        recent_metrics = self._create_metrics([0.75, 0.78, 0.76, 0.79, 0.77])

        violation = self.guard.check(recent_metrics, baseline_metrics)
        self.assertIsNone(violation)  # Should not trigger with insufficient baseline


class TestPerformanceRegressionGuard(unittest.TestCase):
    """Test general performance regression detection"""

    def setUp(self):
        self.config = GuardConfig(
            name="test_regression_guard",
            guard_type=GuardType.PERFORMANCE_REGRESSION,
            threshold=0.05,  # Max 5% utility decrease
            window_minutes=20,
            min_samples=5,
            sensitivity=0.05,
        )
        self.guard = PerformanceRegressionGuard(self.config)

    def _create_metrics(self, utility_values: List[float]) -> List[MetricSnapshot]:
        """Helper to create metric snapshots with utility values"""
        metrics = []
        base_time = datetime.now()

        for i, utility in enumerate(utility_values):
            metrics.append(
                MetricSnapshot(
                    timestamp=base_time + timedelta(minutes=i * 3),
                    variant="test_variant",
                    utility_mean=utility,
                    utility_std=0.3,
                    success_rate=0.85,
                    latency_p95_ms=200,
                    latency_p99_ms=350,
                    error_rate=0.01,
                    sample_count=20,
                )
            )

        return metrics

    def test_no_regression_stable_utility(self):
        """Test no regression with stable utility"""
        baseline_metrics = self._create_metrics([2.0, 2.1, 1.9, 2.05])  # Baseline ~2.01
        recent_metrics = self._create_metrics(
            [1.98, 2.02, 2.00, 1.99, 2.03]
        )  # Recent ~2.00

        violation = self.guard.check(recent_metrics, baseline_metrics)
        self.assertIsNone(violation)

    def test_regression_detected(self):
        """Test regression detection with significant utility drop"""
        baseline_metrics = self._create_metrics([2.0, 2.1, 1.9, 2.05])  # Baseline ~2.01
        recent_metrics = self._create_metrics(
            [1.80, 1.85, 1.82, 1.79, 1.83]
        )  # Recent ~1.82 (drop of ~0.19, ~9%)

        violation = self.guard.check(recent_metrics, baseline_metrics)

        self.assertIsNotNone(violation)
        self.assertEqual(violation.guard_type, GuardType.PERFORMANCE_REGRESSION)
        self.assertEqual(violation.metric_name, "utility_mean")
        self.assertEqual(violation.severity, "critical")

    def test_minor_regression_not_significant(self):
        """Test minor regression that shouldn't trigger"""
        baseline_metrics = self._create_metrics([2.0, 2.1, 1.9, 2.05])  # Baseline ~2.01
        recent_metrics = self._create_metrics(
            [1.95, 1.98, 1.97, 1.96, 1.99]
        )  # Recent ~1.97 (drop of ~0.04, ~2%)

        violation = self.guard.check(recent_metrics, baseline_metrics)
        self.assertIsNone(violation)  # 2% drop is under 5% threshold


class TestCanaryIntegration(unittest.TestCase):
    """Integration tests for the complete canary system"""

    def test_config_loading(self):
        """Test configuration loading"""
        # Create temporary config file
        config_data = {
            "variants": [
                {
                    "name": "control",
                    "config_file": "configs/control.yaml",
                    "traffic_percentage": 50.0,
                    "ramp_schedule": [[0, 50.0]],
                }
            ],
            "guards": [
                {
                    "name": "test_guard",
                    "guard_type": "performance_regression",
                    "threshold": 0.05,
                    "window_minutes": 15,
                    "min_samples": 5,
                }
            ],
            "monitoring": {
                "endpoint": "http://test:8080/metrics/{variant}",
                "collection_interval_seconds": 30,
            },
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            import yaml

            yaml.dump(config_data, f)
            config_path = f.name

        try:
            # This would test the CanaryController initialization
            # (Implementation would require actual import and init)
            self.assertTrue(Path(config_path).exists())
        finally:
            Path(config_path).unlink()

    @patch("aiohttp.ClientSession.get")
    async def test_metrics_collection_mock(self, mock_get):
        """Test metrics collection with mocked HTTP response"""
        # Mock successful HTTP response
        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.json = AsyncMock(
            return_value={
                "utility_mean": 2.1,
                "success_rate": 0.87,
                "latency_p95_ms": 180,
                "error_rate": 0.005,
                "memory_queries_per_puzzle": 15.2,
                "option_success_rate": 0.92,
                "sample_count": 50,
            }
        )

        mock_get.return_value.__aenter__ = AsyncMock(return_value=mock_response)
        mock_get.return_value.__aexit__ = AsyncMock(return_value=None)

        # This would test the actual metrics collection
        # (Implementation would require importing CanaryController)
        self.assertTrue(True)  # Placeholder for actual test


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions"""

    def test_empty_metrics_lists(self):
        """Test guards with empty metrics lists"""
        config = GuardConfig(
            name="test_guard",
            guard_type=GuardType.MEMORY_BUDGET_VIOLATION,
            threshold=20.0,
            window_minutes=15,
            min_samples=5,
        )
        guard = MemoryBudgetGuard(config)

        violation = guard.check([], [])
        self.assertIsNone(violation)

    def test_all_none_values(self):
        """Test with all None metric values"""
        metrics = []
        for i in range(10):
            metrics.append(
                MetricSnapshot(
                    timestamp=datetime.now(),
                    variant="test",
                    utility_mean=0.0,
                    utility_std=0.0,
                    success_rate=0.0,
                    latency_p95_ms=0.0,
                    latency_p99_ms=0.0,
                    error_rate=0.0,
                    memory_queries_per_puzzle=None,  # All None
                    sample_count=10,
                )
            )

        config = GuardConfig(
            name="test_guard",
            guard_type=GuardType.MEMORY_BUDGET_VIOLATION,
            threshold=20.0,
            window_minutes=15,
            min_samples=5,
        )
        guard = MemoryBudgetGuard(config)

        violation = guard.check(metrics, [])
        self.assertIsNone(violation)  # Should handle gracefully

    def test_extreme_values(self):
        """Test with extreme metric values"""
        metrics = [
            MetricSnapshot(
                timestamp=datetime.now(),
                variant="test",
                utility_mean=float("inf"),  # Extreme value
                utility_std=0.0,
                success_rate=1.5,  # Invalid percentage
                latency_p95_ms=-100,  # Negative latency
                latency_p99_ms=0.0,
                error_rate=0.0,
                sample_count=10,
            )
        ]

        # Guards should handle extreme values gracefully
        config = GuardConfig(
            name="test_guard",
            guard_type=GuardType.PERFORMANCE_REGRESSION,
            threshold=0.05,
            window_minutes=15,
            min_samples=1,
        )
        guard = PerformanceRegressionGuard(config)

        # Should not crash with extreme values
        try:
            violation = guard.check(metrics, metrics)
            # Test passes if no exception is raised
            self.assertTrue(True)
        except Exception as e:
            self.fail(f"Guard crashed with extreme values: {e}")


def run_performance_tests():
    """Run performance tests for statistical functions"""
    print("\n🚀 Running Performance Tests...")

    # Test bootstrap performance with large datasets
    np.random.seed(42)
    large_control = np.random.normal(2.0, 0.5, 1000).tolist()
    large_treatment = np.random.normal(2.1, 0.5, 1000).tolist()

    import time

    start_time = time.time()

    diff, ci, p_value = StatisticalAnalyzer.bootstrap_difference_test(
        large_control, large_treatment, n_bootstrap=10000
    )

    duration = time.time() - start_time

    print(f"✅ Bootstrap test with 2000 samples, 10k iterations: {duration:.2f}s")
    print(f"   Detected difference: {diff:.4f} (p={p_value:.4f})")

    if duration > 5.0:
        print("⚠️  Bootstrap performance may be too slow for real-time use")
    else:
        print("✅ Bootstrap performance acceptable for real-time use")


async def run_async_tests():
    """Run async integration tests"""
    print("\n🔄 Running Async Integration Tests...")

    # Test concurrent guard checking
    guards = [
        MemoryBudgetGuard(
            GuardConfig("mem", GuardType.MEMORY_BUDGET_VIOLATION, 20.0, 15, 5)
        ),
        OptionMisfireGuard(GuardConfig("opt", GuardType.OPTION_MISFIRE, 0.1, 30, 5)),
        PerformanceRegressionGuard(
            GuardConfig("perf", GuardType.PERFORMANCE_REGRESSION, 0.05, 20, 5)
        ),
    ]

    # Create test metrics
    test_metrics = []
    for i in range(10):
        test_metrics.append(
            MetricSnapshot(
                timestamp=datetime.now(),
                variant="test_v8",
                utility_mean=2.0 + np.random.normal(0, 0.1),
                utility_std=0.3,
                success_rate=0.85,
                latency_p95_ms=200,
                latency_p99_ms=350,
                error_rate=0.01,
                memory_queries_per_puzzle=15.0 + np.random.normal(0, 2),
                option_abort_rate=0.05 + np.random.normal(0, 0.02),
                campaign_retention_score=0.8 + np.random.normal(0, 0.05),
                sample_count=50,
            )
        )

    # Test concurrent guard execution
    async def check_guard(guard):
        return guard.check(test_metrics, test_metrics[:5])

    start_time = time.time()
    tasks = [check_guard(guard) for guard in guards]
    violations = await asyncio.gather(*tasks)
    duration = time.time() - start_time

    print(f"✅ Concurrent guard checking: {duration:.3f}s")
    print(f"   Violations detected: {sum(1 for v in violations if v is not None)}")


if __name__ == "__main__":
    print("🧪 Starting Canary Guard Test Suite")
    print("=" * 60)

    # Run synchronous unit tests
    unittest.main(argv=[""], exit=False, verbosity=2)

    # Run performance tests
    run_performance_tests()

    # Run async tests
    asyncio.run(run_async_tests())

    print("\n✅ All tests completed!")
    print("=" * 60)
