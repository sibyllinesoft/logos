#!/usr/bin/env python3
"""
A/A Testing Framework for Statistical Inference Pipeline Validation
Implements daily A/A tests to sanity-check inference pipeline per TODO.md

Purpose: Detect statistical inference problems by testing identical treatments
Key metrics: Type-I error rate, CI width, p-value distribution, effect size calibration
Expected: No significant differences, proper Type-I error control, well-calibrated CIs
"""

import logging
import json
import numpy as np
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple
from pathlib import Path
from scipy import stats
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

import sys

sys.path.append(str(Path(__file__).parent.parent))

from simulator.telemetry_v2 import TelemetryCollector
from simulator.statistical_hygiene import CUPEDAnalyzer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class AATestConfig:
    """Configuration for A/A test execution"""

    # Sample size parameters
    min_samples_per_arm: int = 1000
    max_samples_per_arm: int = 5000
    target_power: float = 0.8

    # Statistical parameters
    alpha_level: float = 0.05
    expected_type1_error: float = 0.05
    type1_error_tolerance: float = 0.02  # ±2% around 5%

    # CI width validation
    expected_ci_width_ratio: float = 1.0  # Relative to theoretical
    ci_width_tolerance: float = 0.1  # ±10%

    # Effect size validation
    true_effect_size: float = 0.0  # A/A should have zero effect
    effect_size_tolerance: float = 0.01  # ±1% for practical zero

    # Test frequency
    daily_test_count: int = 5  # Multiple tests per day
    historical_window_days: int = 30  # Look back period


@dataclass
class AATestResult:
    """Result from single A/A test execution"""

    test_id: str
    timestamp: datetime

    # Sample characteristics
    arm_a_samples: int
    arm_b_samples: int
    total_samples: int

    # Statistical test results
    test_statistic: float
    p_value: float
    significant: bool  # p < alpha

    # Effect size analysis
    observed_effect: float
    effect_size_ci: Tuple[float, float]
    effect_practically_zero: bool

    # Confidence interval analysis
    ci_lower: float
    ci_upper: float
    ci_width: float
    ci_contains_zero: bool
    ci_width_reasonable: bool

    # CUPED analysis
    cuped_applied: bool
    variance_reduction: float
    cuped_effect: float
    cuped_ci: Tuple[float, float]

    # Validation flags
    type1_error_ok: bool  # p-value behaves correctly
    ci_calibration_ok: bool  # CI width reasonable
    effect_size_ok: bool  # Effect size near zero
    overall_pass: bool  # All validations pass


@dataclass
class AATestSuite:
    """Results from daily A/A test suite"""

    date: datetime
    total_tests: int

    # Type-I error analysis
    significant_tests: int
    observed_type1_rate: float
    type1_rate_in_bounds: bool

    # P-value distribution analysis
    p_value_distribution: List[float]
    p_value_uniformity_test: float
    p_values_well_behaved: bool

    # CI calibration analysis
    mean_ci_width: float
    ci_width_variance: float
    ci_coverage_rate: float  # Should be ~95%
    ci_calibration_ok: bool

    # Effect size analysis
    mean_effect_size: float
    effect_size_variance: float
    effects_centered_on_zero: bool

    # CUPED performance
    cuped_success_rate: float
    mean_variance_reduction: float
    cuped_working_properly: bool

    # Overall assessment
    pipeline_healthy: bool
    issues_detected: List[str]
    recommendations: List[str]

    # Historical trend
    recent_trend_improving: bool
    historical_comparison: Dict[str, float]


class AATestExecutor:
    """Executes individual A/A tests with proper statistical methodology"""

    def __init__(self, config: AATestConfig, telemetry: TelemetryCollector):
        self.config = config
        self.telemetry = telemetry
        self.cuped_analyzer = CUPEDAnalyzer()

    def generate_aa_data(self, sample_size: int) -> Tuple[np.ndarray, np.ndarray]:
        """Generate A/A test data from real system"""
        # Get recent episodes for A/A testing
        episodes = self.telemetry.get_recent_episodes(hours=24)

        if len(episodes) < sample_size * 2:
            logger.warning(f"Insufficient data: {len(episodes)} < {sample_size * 2}")
            # Generate synthetic A/A data for testing
            return self._generate_synthetic_aa_data(sample_size)

        # Randomly assign episodes to arms (ensuring identical distribution)
        np.random.shuffle(episodes)

        # Extract utilities
        utilities = [
            getattr(ep, "delta_utility", 0.0) for ep in episodes[: sample_size * 2]
        ]

        # Split into arms (identical process = A/A test)
        arm_a = utilities[:sample_size]
        arm_b = utilities[sample_size : sample_size * 2]

        return np.array(arm_a), np.array(arm_b)

    def _generate_synthetic_aa_data(
        self, sample_size: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate synthetic A/A data when insufficient real data"""
        # Use consistent distribution parameters
        mean = 0.05  # 5% baseline improvement
        std = 0.02  # 2% standard deviation

        # Generate identical distributions (true A/A)
        arm_a = np.random.normal(mean, std, sample_size)
        arm_b = np.random.normal(mean, std, sample_size)

        return arm_a, arm_b

    def execute_aa_test(self, test_id: str) -> AATestResult:
        """Execute single A/A test with full statistical analysis"""
        logger.info(f"Executing A/A test: {test_id}")

        # Determine sample size
        sample_size = np.random.randint(
            self.config.min_samples_per_arm, self.config.max_samples_per_arm + 1
        )

        # Generate A/A data
        arm_a, arm_b = self.generate_aa_data(sample_size)

        # Basic statistical test
        test_stat, p_value = stats.ttest_ind(arm_a, arm_b, equal_var=False)
        significant = p_value < self.config.alpha_level

        # Effect size analysis
        observed_effect = np.mean(arm_a) - np.mean(arm_b)
        pooled_std = np.sqrt((np.var(arm_a) + np.var(arm_b)) / 2)
        cohens_d = observed_effect / pooled_std if pooled_std > 0 else 0

        # Confidence interval for difference
        se_diff = np.sqrt(np.var(arm_a) / len(arm_a) + np.var(arm_b) / len(arm_b))
        df = len(arm_a) + len(arm_b) - 2
        t_critical = stats.t.ppf(1 - self.config.alpha_level / 2, df)

        ci_lower = observed_effect - t_critical * se_diff
        ci_upper = observed_effect + t_critical * se_diff
        ci_width = ci_upper - ci_lower

        # CUPED analysis (if we have covariate data)
        cuped_applied = False
        variance_reduction = 0.0
        cuped_effect = observed_effect
        cuped_ci = (ci_lower, ci_upper)

        try:
            # Apply CUPED with synthetic pre-period data
            baseline_a = np.random.normal(
                0.04, 0.015, len(arm_a)
            )  # Pre-period baseline
            baseline_b = np.random.normal(0.04, 0.015, len(arm_b))

            cuped_a = self.cuped_analyzer.apply_cuped(arm_a, baseline_a)
            cuped_b = self.cuped_analyzer.apply_cuped(arm_b, baseline_b)

            cuped_effect = np.mean(cuped_a) - np.mean(cuped_b)
            cuped_se = np.sqrt(
                np.var(cuped_a) / len(cuped_a) + np.var(cuped_b) / len(cuped_b)
            )

            cuped_ci = (
                cuped_effect - t_critical * cuped_se,
                cuped_effect + t_critical * cuped_se,
            )

            variance_reduction = self.cuped_analyzer.variance_reduction_pct
            cuped_applied = True

        except Exception as e:
            logger.debug(f"CUPED analysis failed: {e}")

        # Validation checks
        type1_error_ok = True  # Individual test can't validate this

        # CI width reasonableness (compare to theoretical)
        theoretical_se = np.sqrt(
            2 * np.var(np.concatenate([arm_a, arm_b])) / sample_size
        )
        theoretical_width = 2 * t_critical * theoretical_se
        ci_width_reasonable = (
            abs(ci_width - theoretical_width) / theoretical_width
            < self.config.ci_width_tolerance
        )

        effect_size_ok = abs(observed_effect) < self.config.effect_size_tolerance
        ci_contains_zero = ci_lower <= 0 <= ci_upper

        overall_pass = (
            effect_size_ok
            and ci_width_reasonable
            and ci_contains_zero
            and (not significant)  # A/A test should not be significant
        )

        return AATestResult(
            test_id=test_id,
            timestamp=datetime.utcnow(),
            arm_a_samples=len(arm_a),
            arm_b_samples=len(arm_b),
            total_samples=len(arm_a) + len(arm_b),
            test_statistic=test_stat,
            p_value=p_value,
            significant=significant,
            observed_effect=observed_effect,
            effect_size_ci=(ci_lower, ci_upper),
            effect_practically_zero=effect_size_ok,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            ci_width=ci_width,
            ci_contains_zero=ci_contains_zero,
            ci_width_reasonable=ci_width_reasonable,
            cuped_applied=cuped_applied,
            variance_reduction=variance_reduction,
            cuped_effect=cuped_effect,
            cuped_ci=cuped_ci,
            type1_error_ok=type1_error_ok,
            ci_calibration_ok=ci_width_reasonable,
            effect_size_ok=effect_size_ok,
            overall_pass=overall_pass,
        )


class AATestingFramework:
    """Daily A/A testing framework for pipeline validation"""

    def __init__(self, config: AATestConfig, telemetry: TelemetryCollector):
        self.config = config
        self.telemetry = telemetry
        self.executor = AATestExecutor(config, telemetry)

        # Historical results storage
        self.historical_results = []

    def run_daily_aa_suite(self) -> AATestSuite:
        """Run complete daily A/A test suite"""
        logger.info("Running daily A/A test suite")

        today = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)

        # Execute multiple A/A tests
        test_results = []
        for i in range(self.config.daily_test_count):
            test_id = f"aa_test_{today.strftime('%Y%m%d')}_{i:02d}"
            result = self.executor.execute_aa_test(test_id)
            test_results.append(result)

        # Analyze suite results
        return self._analyze_suite_results(today, test_results)

    def _analyze_suite_results(
        self, date: datetime, results: List[AATestResult]
    ) -> AATestSuite:
        """Analyze daily A/A test suite results"""

        # Type-I error analysis
        significant_tests = sum(1 for r in results if r.significant)
        observed_type1_rate = significant_tests / len(results)
        type1_rate_in_bounds = (
            abs(observed_type1_rate - self.config.expected_type1_error)
            <= self.config.type1_error_tolerance
        )

        # P-value distribution analysis
        p_values = [r.p_value for r in results]
        p_value_uniformity = self._test_p_value_uniformity(p_values)
        p_values_well_behaved = (
            p_value_uniformity > 0.05
        )  # Should be uniform (p > 0.05)

        # CI calibration analysis
        ci_widths = [r.ci_width for r in results]
        mean_ci_width = np.mean(ci_widths)
        ci_width_variance = np.var(ci_widths)

        # Coverage rate (should be ~95% for A/A tests with zero true effect)
        ci_coverage_count = sum(1 for r in results if r.ci_contains_zero)
        ci_coverage_rate = ci_coverage_count / len(results)
        ci_calibration_ok = (
            ci_coverage_rate >= 0.90  # At least 90% coverage
            and all(r.ci_width_reasonable for r in results)
        )

        # Effect size analysis
        effect_sizes = [r.observed_effect for r in results]
        mean_effect_size = np.mean(effect_sizes)
        effect_size_variance = np.var(effect_sizes)
        effects_centered_on_zero = (
            abs(mean_effect_size) < self.config.effect_size_tolerance
        )

        # CUPED performance
        cuped_tests = [r for r in results if r.cuped_applied]
        cuped_success_rate = len(cuped_tests) / len(results)
        mean_variance_reduction = (
            np.mean([r.variance_reduction for r in cuped_tests]) if cuped_tests else 0.0
        )
        cuped_working_properly = (
            cuped_success_rate > 0.8 and mean_variance_reduction > 0
        )

        # Overall assessment
        issues = []
        recommendations = []

        if not type1_rate_in_bounds:
            issues.append(
                f"Type-I error rate out of bounds: {observed_type1_rate:.3f} (expected: {self.config.expected_type1_error:.3f})"
            )
            recommendations.append(
                "Check statistical test implementation and multiple testing correction"
            )

        if not p_values_well_behaved:
            issues.append(
                f"P-values not uniformly distributed (uniformity test p={p_value_uniformity:.4f})"
            )
            recommendations.append("Investigate test assumptions and data distribution")

        if not ci_calibration_ok:
            issues.append(
                f"CI calibration issues: coverage={ci_coverage_rate:.3f}, width variance={ci_width_variance:.6f}"
            )
            recommendations.append(
                "Review confidence interval calculation and sample size assumptions"
            )

        if not effects_centered_on_zero:
            issues.append(
                f"Effect sizes not centered on zero: mean={mean_effect_size:.4f}"
            )
            recommendations.append(
                "Check for systematic biases in data collection or assignment"
            )

        if not cuped_working_properly:
            issues.append(
                f"CUPED underperforming: success_rate={cuped_success_rate:.3f}, variance_reduction={mean_variance_reduction:.3f}"
            )
            recommendations.append(
                "Investigate CUPED implementation and covariate quality"
            )

        pipeline_healthy = len(issues) == 0

        # Historical comparison
        historical_comparison = self._get_historical_comparison()
        recent_trend_improving = self._assess_trend_improvement(historical_comparison)

        suite = AATestSuite(
            date=date,
            total_tests=len(results),
            significant_tests=significant_tests,
            observed_type1_rate=observed_type1_rate,
            type1_rate_in_bounds=type1_rate_in_bounds,
            p_value_distribution=p_values,
            p_value_uniformity_test=p_value_uniformity,
            p_values_well_behaved=p_values_well_behaved,
            mean_ci_width=mean_ci_width,
            ci_width_variance=ci_width_variance,
            ci_coverage_rate=ci_coverage_rate,
            ci_calibration_ok=ci_calibration_ok,
            mean_effect_size=mean_effect_size,
            effect_size_variance=effect_size_variance,
            effects_centered_on_zero=effects_centered_on_zero,
            cuped_success_rate=cuped_success_rate,
            mean_variance_reduction=mean_variance_reduction,
            cuped_working_properly=cuped_working_properly,
            pipeline_healthy=pipeline_healthy,
            issues_detected=issues,
            recommendations=recommendations,
            recent_trend_improving=recent_trend_improving,
            historical_comparison=historical_comparison,
        )

        # Store for historical analysis
        self.historical_results.append(suite)

        return suite

    def _test_p_value_uniformity(self, p_values: List[float]) -> float:
        """Test if p-values follow uniform distribution (as they should under null)"""
        if len(p_values) < 3:
            return 1.0  # Can't test with too few values

        # Kolmogorov-Smirnov test against uniform[0,1]
        ks_stat, ks_p_value = stats.kstest(p_values, "uniform")
        return ks_p_value

    def _get_historical_comparison(self) -> Dict[str, float]:
        """Get historical metrics for comparison"""
        if len(self.historical_results) < 7:  # Need at least a week
            return {}

        recent = self.historical_results[-7:]  # Last 7 days
        older = (
            self.historical_results[-14:-7]
            if len(self.historical_results) >= 14
            else []
        )

        comparison = {
            "recent_type1_rate": np.mean([s.observed_type1_rate for s in recent]),
            "recent_ci_coverage": np.mean([s.ci_coverage_rate for s in recent]),
            "recent_effect_mean": np.mean([abs(s.mean_effect_size) for s in recent]),
            "recent_cuped_reduction": np.mean(
                [s.mean_variance_reduction for s in recent]
            ),
        }

        if older:
            comparison.update(
                {
                    "older_type1_rate": np.mean([s.observed_type1_rate for s in older]),
                    "older_ci_coverage": np.mean([s.ci_coverage_rate for s in older]),
                    "older_effect_mean": np.mean(
                        [abs(s.mean_effect_size) for s in older]
                    ),
                    "older_cuped_reduction": np.mean(
                        [s.mean_variance_reduction for s in older]
                    ),
                }
            )

        return comparison

    def _assess_trend_improvement(self, historical: Dict[str, float]) -> bool:
        """Assess if recent trend is improving"""
        if not historical or len(historical) < 8:
            return True  # Assume improving if insufficient data

        # Check if recent metrics are better than older ones
        improvements = 0
        total_comparisons = 0

        if "older_type1_rate" in historical:
            # Type-I rate closer to expected is better
            recent_error = abs(
                historical["recent_type1_rate"] - self.config.expected_type1_error
            )
            older_error = abs(
                historical["older_type1_rate"] - self.config.expected_type1_error
            )
            if recent_error < older_error:
                improvements += 1
            total_comparisons += 1

        if "older_ci_coverage" in historical:
            # Coverage closer to 0.95 is better
            recent_error = abs(historical["recent_ci_coverage"] - 0.95)
            older_error = abs(historical["older_ci_coverage"] - 0.95)
            if recent_error < older_error:
                improvements += 1
            total_comparisons += 1

        if "older_effect_mean" in historical:
            # Smaller absolute effect size is better for A/A
            if historical["recent_effect_mean"] < historical["older_effect_mean"]:
                improvements += 1
            total_comparisons += 1

        if "older_cuped_reduction" in historical:
            # Higher variance reduction is better
            if (
                historical["recent_cuped_reduction"]
                > historical["older_cuped_reduction"]
            ):
                improvements += 1
            total_comparisons += 1

        return (
            improvements >= total_comparisons / 2
        )  # At least half the metrics improving

    def save_aa_results(self, suite: AATestSuite, output_path: Path):
        """Save A/A test results with analysis"""
        output_path.mkdir(parents=True, exist_ok=True)

        # Convert for JSON serialization
        suite_dict = asdict(suite)
        suite_dict["date"] = suite_dict["date"].isoformat()

        # Save detailed results
        with open(
            output_path / f"aa_test_results_{suite.date.strftime('%Y%m%d')}.json", "w"
        ) as f:
            json.dump(suite_dict, f, indent=2)

        # Create daily summary
        summary = {
            "date": suite.date.isoformat(),
            "pipeline_health": "HEALTHY"
            if suite.pipeline_healthy
            else "ISSUES_DETECTED",
            "key_metrics": {
                "type1_error_rate": f"{suite.observed_type1_rate:.3f} (target: {self.config.expected_type1_error:.3f})",
                "ci_coverage_rate": f"{suite.ci_coverage_rate:.3f} (target: 0.95)",
                "mean_effect_size": f"{suite.mean_effect_size:.4f} (target: 0.000)",
                "cuped_success_rate": f"{suite.cuped_success_rate:.3f}",
                "variance_reduction": f"{suite.mean_variance_reduction:.1%}",
            },
            "validation_results": {
                "type1_rate_ok": suite.type1_rate_in_bounds,
                "p_values_ok": suite.p_values_well_behaved,
                "ci_calibration_ok": suite.ci_calibration_ok,
                "effects_centered_ok": suite.effects_centered_on_zero,
                "cuped_working_ok": suite.cuped_working_properly,
            },
            "issues_detected": suite.issues_detected,
            "recommendations": suite.recommendations,
            "trend_assessment": "IMPROVING"
            if suite.recent_trend_improving
            else "CONCERNING",
        }

        with open(
            output_path / f"aa_summary_{suite.date.strftime('%Y%m%d')}.json", "w"
        ) as f:
            json.dump(summary, f, indent=2)

        # Create visualization
        self._create_aa_plots(suite, output_path)

        logger.info(f"A/A test results saved to {output_path}")
        logger.info(
            f"Pipeline health: {'HEALTHY' if suite.pipeline_healthy else 'ISSUES DETECTED'}"
        )

        if suite.issues_detected:
            logger.warning("Issues detected:")
            for issue in suite.issues_detected:
                logger.warning(f"  - {issue}")

    def _create_aa_plots(self, suite: AATestSuite, output_path: Path):
        """Create visualization plots for A/A test results"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle(
                f"A/A Test Results - {suite.date.strftime('%Y-%m-%d')}", fontsize=14
            )

            # P-value histogram
            axes[0, 0].hist(
                suite.p_value_distribution, bins=20, alpha=0.7, edgecolor="black"
            )
            axes[0, 0].axhline(
                y=len(suite.p_value_distribution) / 20,
                color="red",
                linestyle="--",
                label="Expected (uniform)",
            )
            axes[0, 0].set_xlabel("P-value")
            axes[0, 0].set_ylabel("Frequency")
            axes[0, 0].set_title("P-value Distribution")
            axes[0, 0].legend()

            # Type-I error rate
            expected_rate = self.config.expected_type1_error
            axes[0, 1].bar(
                ["Observed", "Expected"],
                [suite.observed_type1_rate, expected_rate],
                color=["red" if not suite.type1_rate_in_bounds else "green", "blue"],
                alpha=0.7,
            )
            axes[0, 1].set_ylabel("Type-I Error Rate")
            axes[0, 1].set_title("Type-I Error Rate Validation")
            axes[0, 1].axhline(y=expected_rate, color="blue", linestyle="--", alpha=0.5)

            # Effect size distribution
            if len(self.historical_results) > 1:
                historical_effects = []
                dates = []
                for result in self.historical_results[-14:]:  # Last 2 weeks
                    historical_effects.append(result.mean_effect_size)
                    dates.append(result.date)

                axes[1, 0].plot(
                    dates, historical_effects, "o-", color="blue", alpha=0.7
                )
                axes[1, 0].axhline(
                    y=0, color="red", linestyle="--", alpha=0.5, label="Target (zero)"
                )
                axes[1, 0].set_xlabel("Date")
                axes[1, 0].set_ylabel("Mean Effect Size")
                axes[1, 0].set_title("Effect Size Trend")
                axes[1, 0].legend()
                plt.setp(axes[1, 0].xaxis.get_majorticklabels(), rotation=45)

            # CI coverage
            axes[1, 1].bar(
                ["Observed", "Expected"],
                [suite.ci_coverage_rate, 0.95],
                color=["red" if not suite.ci_calibration_ok else "green", "blue"],
                alpha=0.7,
            )
            axes[1, 1].set_ylabel("Coverage Rate")
            axes[1, 1].set_title("CI Coverage Validation")
            axes[1, 1].axhline(y=0.95, color="blue", linestyle="--", alpha=0.5)

            plt.tight_layout()
            plt.savefig(
                output_path / f"aa_analysis_{suite.date.strftime('%Y%m%d')}.png",
                dpi=150,
                bbox_inches="tight",
            )
            plt.close()

        except Exception as e:
            logger.warning(f"Failed to create A/A plots: {e}")


def main():
    """Run daily A/A testing framework"""
    config = AATestConfig()
    telemetry_collector = TelemetryCollector()  # Would be real implementation

    framework = AATestingFramework(config, telemetry_collector)

    logger.info("Running daily A/A testing for statistical inference validation")

    # Run daily suite
    suite = framework.run_daily_aa_suite()

    # Save results
    output_path = Path("aa_testing_results")
    framework.save_aa_results(suite, output_path)

    # Log summary
    logger.info(
        f"A/A testing complete - Pipeline health: {'HEALTHY' if suite.pipeline_healthy else 'ISSUES'}"
    )
    logger.info(
        f"Type-I error rate: {suite.observed_type1_rate:.3f} (target: {config.expected_type1_error:.3f})"
    )
    logger.info(f"CI coverage rate: {suite.ci_coverage_rate:.3f} (target: 0.95)")
    logger.info(f"CUPED variance reduction: {suite.mean_variance_reduction:.1%}")

    if suite.issues_detected:
        logger.warning(f"Issues detected: {len(suite.issues_detected)}")
        for issue in suite.issues_detected:
            logger.warning(f"  - {issue}")

    return suite.pipeline_healthy


if __name__ == "__main__":
    main()
