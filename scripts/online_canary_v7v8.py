#!/usr/bin/env python3
"""
Enhanced Online Canary Testing for V7/V8 Research Programs

Implements sophisticated A/B/n testing with V7/V8-specific guards:
- Memory query budget monitoring
- Option misfire detection
- Forgetting/regression detection
- Automated promotion/reversion decisions
- Real-time performance analysis

Usage:
    python scripts/online_canary_v7v8.py --config configs/canary_v7v8.yaml
"""

import asyncio
import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
import numpy as np
import yaml
import aiohttp
import aiofiles

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class CanaryStatus(Enum):
    """Canary deployment status"""

    INITIALIZING = "initializing"
    RAMPING_UP = "ramping_up"
    MONITORING = "monitoring"
    PROMOTING = "promoting"
    REVERTING = "reverting"
    COMPLETED = "completed"
    FAILED = "failed"


class GuardType(Enum):
    """Types of safety guards"""

    PERFORMANCE_REGRESSION = "performance_regression"
    ERROR_RATE_SPIKE = "error_rate_spike"
    MEMORY_BUDGET_VIOLATION = "memory_budget_violation"
    OPTION_MISFIRE = "option_misfire"
    FORGETTING_DETECTION = "forgetting_detection"
    LATENCY_DEGRADATION = "latency_degradation"
    SUCCESS_RATE_DROP = "success_rate_drop"


@dataclass
class GuardConfig:
    """Configuration for a specific guard"""

    name: str
    guard_type: GuardType
    threshold: float
    window_minutes: int
    min_samples: int
    sensitivity: float = 0.05
    enabled: bool = True


@dataclass
class VariantConfig:
    """Configuration for a canary variant"""

    name: str
    config_file: str
    traffic_percentage: float
    ramp_schedule: List[Tuple[int, float]]  # (minutes, percentage)


@dataclass
class MetricSnapshot:
    """Point-in-time metrics for a variant"""

    timestamp: datetime
    variant: str

    # Core performance metrics
    utility_mean: float
    utility_std: float
    success_rate: float
    latency_p95_ms: float
    latency_p99_ms: float
    error_rate: float

    # V7-specific metrics
    chain_efficiency: Optional[float] = None
    voi_nonmyopic_ratio: Optional[float] = None
    probe_sequence_length: Optional[float] = None

    # V8-specific metrics
    memory_queries_per_puzzle: Optional[float] = None
    memory_hit_rate: Optional[float] = None
    option_success_rate: Optional[float] = None
    option_abort_rate: Optional[float] = None
    campaign_retention_score: Optional[float] = None

    # Resource utilization
    cpu_utilization: Optional[float] = None
    memory_utilization_mb: Optional[float] = None

    # Sample size for statistical power
    sample_count: int = 0


@dataclass
class GuardViolation:
    """Details of a guard violation"""

    guard_name: str
    guard_type: GuardType
    timestamp: datetime
    variant: str
    metric_name: str
    current_value: float
    threshold: float
    confidence: float
    details: str
    severity: str  # "warning", "critical"


class StatisticalAnalyzer:
    """Statistical analysis for A/B testing"""

    @staticmethod
    def wilson_confidence_interval(
        successes: int, n: int, z: float = 1.96
    ) -> Tuple[float, float]:
        """Wilson score interval for proportions"""
        if n == 0:
            return (0.0, 1.0)

        p = successes / n
        denominator = 1 + z**2 / n
        centre_adjusted_probability = p + z**2 / (2 * n)
        adjusted_standard_deviation = np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)

        lower_bound = (
            centre_adjusted_probability - z * adjusted_standard_deviation
        ) / denominator
        upper_bound = (
            centre_adjusted_probability + z * adjusted_standard_deviation
        ) / denominator

        return (max(0, lower_bound), min(1, upper_bound))

    @staticmethod
    def bootstrap_difference_test(
        control_values: List[float],
        treatment_values: List[float],
        n_bootstrap: int = 1000,
        alpha: float = 0.05,
    ) -> Tuple[float, Tuple[float, float], float]:
        """Bootstrap test for difference in means"""

        if len(control_values) < 5 or len(treatment_values) < 5:
            return 0.0, (0.0, 0.0), 1.0

        control_mean = np.mean(control_values)
        treatment_mean = np.mean(treatment_values)
        observed_diff = treatment_mean - control_mean

        # Bootstrap resampling
        bootstrap_diffs = []
        for _ in range(n_bootstrap):
            boot_control = np.random.choice(
                control_values, size=len(control_values), replace=True
            )
            boot_treatment = np.random.choice(
                treatment_values, size=len(treatment_values), replace=True
            )
            bootstrap_diffs.append(np.mean(boot_treatment) - np.mean(boot_control))

        # Confidence interval
        ci_lower = np.percentile(bootstrap_diffs, 100 * alpha / 2)
        ci_upper = np.percentile(bootstrap_diffs, 100 * (1 - alpha / 2))

        # P-value (two-tailed)
        p_value = 2 * min(
            np.mean(np.array(bootstrap_diffs) >= observed_diff),
            np.mean(np.array(bootstrap_diffs) <= observed_diff),
        )

        return observed_diff, (ci_lower, ci_upper), p_value


class MemoryBudgetGuard:
    """V8-specific guard for memory query budget violations"""

    def __init__(self, config: GuardConfig):
        self.config = config
        self.violation_history: List[datetime] = []

    def check(
        self, metrics: List[MetricSnapshot], baseline_metrics: List[MetricSnapshot]
    ) -> Optional[GuardViolation]:
        """Check for memory budget violations"""

        if not metrics or not any(
            m.memory_queries_per_puzzle is not None for m in metrics
        ):
            return None

        recent_queries = [
            m.memory_queries_per_puzzle
            for m in metrics[-self.config.min_samples :]
            if m.memory_queries_per_puzzle is not None
        ]

        if len(recent_queries) < self.config.min_samples:
            return None

        avg_queries = np.mean(recent_queries)

        # Check against absolute budget
        if avg_queries > self.config.threshold:
            return GuardViolation(
                guard_name=self.config.name,
                guard_type=self.config.guard_type,
                timestamp=datetime.now(),
                variant=metrics[-1].variant,
                metric_name="memory_queries_per_puzzle",
                current_value=avg_queries,
                threshold=self.config.threshold,
                confidence=1.0,  # Hard budget limit
                details=f"Memory queries per puzzle ({avg_queries:.2f}) exceeds budget ({self.config.threshold})",
                severity="critical",
            )

        return None


class OptionMisfireGuard:
    """V8-specific guard for option execution failures"""

    def __init__(self, config: GuardConfig):
        self.config = config

    def check(
        self, metrics: List[MetricSnapshot], baseline_metrics: List[MetricSnapshot]
    ) -> Optional[GuardViolation]:
        """Check for excessive option misfires/aborts"""

        if not metrics or not any(m.option_abort_rate is not None for m in metrics):
            return None

        recent_aborts = [
            m.option_abort_rate
            for m in metrics[-self.config.min_samples :]
            if m.option_abort_rate is not None
        ]

        if len(recent_aborts) < self.config.min_samples:
            return None

        avg_abort_rate = np.mean(recent_aborts)

        if avg_abort_rate > self.config.threshold:
            # Calculate confidence using Wilson interval
            total_samples = sum(
                m.sample_count
                for m in metrics[-self.config.min_samples :]
                if m.option_abort_rate is not None
            )
            abort_count = int(avg_abort_rate * total_samples)

            _, ci_upper = StatisticalAnalyzer.wilson_confidence_interval(
                abort_count, total_samples
            )

            confidence = (
                1.0 - self.config.sensitivity
                if ci_upper > self.config.threshold
                else 0.5
            )

            return GuardViolation(
                guard_name=self.config.name,
                guard_type=self.config.guard_type,
                timestamp=datetime.now(),
                variant=metrics[-1].variant,
                metric_name="option_abort_rate",
                current_value=avg_abort_rate,
                threshold=self.config.threshold,
                confidence=confidence,
                details=f"Option abort rate ({avg_abort_rate:.3f}) exceeds threshold ({self.config.threshold})",
                severity="warning" if confidence < 0.95 else "critical",
            )

        return None


class ForgettingDetectionGuard:
    """V8-specific guard for detecting forgetting/regression across campaigns"""

    def __init__(self, config: GuardConfig):
        self.config = config

    def check(
        self, metrics: List[MetricSnapshot], baseline_metrics: List[MetricSnapshot]
    ) -> Optional[GuardViolation]:
        """Check for forgetting by comparing campaign retention scores"""

        if not metrics or not baseline_metrics:
            return None

        # Get recent retention scores
        recent_retention = [
            m.campaign_retention_score
            for m in metrics[-self.config.min_samples :]
            if m.campaign_retention_score is not None
        ]

        baseline_retention = [
            m.campaign_retention_score
            for m in baseline_metrics
            if m.campaign_retention_score is not None
        ]

        if (
            len(recent_retention) < self.config.min_samples
            or len(baseline_retention) < 3
        ):
            return None

        # Statistical test for degradation
        diff, ci, p_value = StatisticalAnalyzer.bootstrap_difference_test(
            baseline_retention, recent_retention, alpha=self.config.sensitivity
        )

        # Check if retention has significantly decreased
        if diff < -self.config.threshold and p_value < self.config.sensitivity:
            return GuardViolation(
                guard_name=self.config.name,
                guard_type=self.config.guard_type,
                timestamp=datetime.now(),
                variant=metrics[-1].variant,
                metric_name="campaign_retention_score",
                current_value=np.mean(recent_retention),
                threshold=np.mean(baseline_retention) - self.config.threshold,
                confidence=1 - p_value,
                details=f"Campaign retention decreased by {-diff:.3f} (p={p_value:.4f})",
                severity="critical",
            )

        return None


class PerformanceRegressionGuard:
    """General guard for performance regressions"""

    def __init__(self, config: GuardConfig):
        self.config = config

    def check(
        self, metrics: List[MetricSnapshot], baseline_metrics: List[MetricSnapshot]
    ) -> Optional[GuardViolation]:
        """Check for utility/success rate regressions"""

        if not metrics or not baseline_metrics:
            return None

        # Check utility regression
        recent_utility = [m.utility_mean for m in metrics[-self.config.min_samples :]]
        baseline_utility = [m.utility_mean for m in baseline_metrics]

        if (
            len(recent_utility) >= self.config.min_samples
            and len(baseline_utility) >= 3
        ):
            diff, ci, p_value = StatisticalAnalyzer.bootstrap_difference_test(
                baseline_utility, recent_utility, alpha=self.config.sensitivity
            )

            # Check for significant utility decrease
            relative_change = (
                diff / np.mean(baseline_utility) if np.mean(baseline_utility) > 0 else 0
            )

            if (
                relative_change < -self.config.threshold
                and p_value < self.config.sensitivity
            ):
                return GuardViolation(
                    guard_name=self.config.name,
                    guard_type=self.config.guard_type,
                    timestamp=datetime.now(),
                    variant=metrics[-1].variant,
                    metric_name="utility_mean",
                    current_value=np.mean(recent_utility),
                    threshold=np.mean(baseline_utility) * (1 - self.config.threshold),
                    confidence=1 - p_value,
                    details=f"Utility decreased by {-relative_change:.1%} (p={p_value:.4f})",
                    severity="critical",
                )

        return None


class CanaryController:
    """Main controller for canary deployments"""

    def __init__(self, config_path: str):
        self.config_path = Path(config_path)
        self.config = self._load_config()

        # Initialize components
        self.variants = self._setup_variants()
        self.guards = self._setup_guards()
        self.metrics_history: Dict[str, List[MetricSnapshot]] = {
            variant.name: [] for variant in self.variants
        }
        self.baseline_metrics: Dict[str, List[MetricSnapshot]] = {}

        # State
        self.status = CanaryStatus.INITIALIZING
        self.start_time = datetime.now()
        self.violations: List[GuardViolation] = []
        self.current_traffic_split: Dict[str, float] = {}

        # Output paths
        self.log_dir = Path("artifacts/canary_logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def _load_config(self) -> Dict[str, Any]:
        """Load canary configuration"""
        with open(self.config_path) as f:
            return yaml.safe_load(f)

    def _setup_variants(self) -> List[VariantConfig]:
        """Setup variant configurations"""
        variants = []
        for variant_config in self.config["variants"]:
            variants.append(VariantConfig(**variant_config))
        return variants

    def _setup_guards(self) -> List[Any]:
        """Setup safety guards"""
        guards = []

        for guard_config in self.config["guards"]:
            guard_type = GuardType(guard_config["guard_type"])
            config = GuardConfig(**guard_config)

            if guard_type == GuardType.MEMORY_BUDGET_VIOLATION:
                guards.append(MemoryBudgetGuard(config))
            elif guard_type == GuardType.OPTION_MISFIRE:
                guards.append(OptionMisfireGuard(config))
            elif guard_type == GuardType.FORGETTING_DETECTION:
                guards.append(ForgettingDetectionGuard(config))
            elif guard_type == GuardType.PERFORMANCE_REGRESSION:
                guards.append(PerformanceRegressionGuard(config))

        return guards

    async def _collect_metrics(self, variant: str) -> Optional[MetricSnapshot]:
        """Collect metrics for a variant from monitoring endpoint"""
        try:
            endpoint = self.config["monitoring"]["endpoint"].format(variant=variant)

            async with aiohttp.ClientSession() as session:
                async with session.get(endpoint) as response:
                    if response.status != 200:
                        logger.warning(
                            f"Failed to collect metrics for {variant}: {response.status}"
                        )
                        return None

                    data = await response.json()

                    # Parse metrics from monitoring data
                    return MetricSnapshot(
                        timestamp=datetime.now(),
                        variant=variant,
                        utility_mean=data.get("utility_mean", 0.0),
                        utility_std=data.get("utility_std", 0.0),
                        success_rate=data.get("success_rate", 0.0),
                        latency_p95_ms=data.get("latency_p95_ms", 0.0),
                        latency_p99_ms=data.get("latency_p99_ms", 0.0),
                        error_rate=data.get("error_rate", 0.0),
                        chain_efficiency=data.get("chain_efficiency"),
                        voi_nonmyopic_ratio=data.get("voi_nonmyopic_ratio"),
                        probe_sequence_length=data.get("probe_sequence_length"),
                        memory_queries_per_puzzle=data.get("memory_queries_per_puzzle"),
                        memory_hit_rate=data.get("memory_hit_rate"),
                        option_success_rate=data.get("option_success_rate"),
                        option_abort_rate=data.get("option_abort_rate"),
                        campaign_retention_score=data.get("campaign_retention_score"),
                        cpu_utilization=data.get("cpu_utilization"),
                        memory_utilization_mb=data.get("memory_utilization_mb"),
                        sample_count=data.get("sample_count", 1),
                    )

        except Exception as e:
            logger.error(f"Error collecting metrics for {variant}: {e}")
            return None

    def _check_guards(self) -> List[GuardViolation]:
        """Check all guards for violations"""
        violations = []

        for guard in self.guards:
            for variant in self.variants:
                variant_metrics = self.metrics_history.get(variant.name, [])
                baseline_metrics = self.baseline_metrics.get(variant.name, [])

                violation = guard.check(variant_metrics, baseline_metrics)
                if violation:
                    violations.append(violation)
                    logger.warning(f"Guard violation: {violation.details}")

        return violations

    def _should_promote(self) -> bool:
        """Decide if canary should be promoted"""

        # Check if we have sufficient runtime
        runtime_hours = (datetime.now() - self.start_time).total_seconds() / 3600
        if runtime_hours < self.config["promotion"]["min_runtime_hours"]:
            return False

        # Check for recent violations
        recent_violations = [
            v
            for v in self.violations
            if (datetime.now() - v.timestamp).total_seconds() < 3600  # Last hour
        ]

        if any(v.severity == "critical" for v in recent_violations):
            return False

        # Check statistical significance for improvement
        control_variant = self.config["promotion"]["control_variant"]
        treatment_variants = [
            v.name for v in self.variants if v.name != control_variant
        ]

        control_metrics = self.metrics_history.get(control_variant, [])

        for treatment in treatment_variants:
            treatment_metrics = self.metrics_history.get(treatment, [])

            if len(control_metrics) < 10 or len(treatment_metrics) < 10:
                continue

            # Test for utility improvement
            control_utility = [m.utility_mean for m in control_metrics[-20:]]
            treatment_utility = [m.utility_mean for m in treatment_metrics[-20:]]

            diff, ci, p_value = StatisticalAnalyzer.bootstrap_difference_test(
                control_utility, treatment_utility, alpha=0.05
            )

            improvement_threshold = self.config["promotion"][
                "min_improvement_threshold"
            ]

            if diff > improvement_threshold and p_value < 0.05:
                logger.info(
                    f"Variant {treatment} shows significant improvement: {diff:.3f} (p={p_value:.4f})"
                )
                return True

        return False

    def _should_revert(self) -> bool:
        """Decide if canary should be reverted"""

        # Check for critical violations in last 15 minutes
        recent_critical = [
            v
            for v in self.violations
            if (datetime.now() - v.timestamp).total_seconds() < 900
            and v.severity == "critical"
        ]

        return len(recent_critical) > 0

    async def _update_traffic_split(self) -> None:
        """Update traffic split based on ramp schedule"""

        runtime_minutes = (datetime.now() - self.start_time).total_seconds() / 60

        new_split = {}
        for variant in self.variants:
            # Find current traffic percentage based on ramp schedule
            current_percentage = 0.0
            for minutes, percentage in variant.ramp_schedule:
                if runtime_minutes >= minutes:
                    current_percentage = percentage
                else:
                    break

            new_split[variant.name] = current_percentage

        # Update traffic split if changed
        if new_split != self.current_traffic_split:
            self.current_traffic_split = new_split
            logger.info(f"Updated traffic split: {new_split}")

            # Send traffic update to load balancer
            try:
                endpoint = self.config["traffic_control"]["endpoint"]
                async with aiohttp.ClientSession() as session:
                    await session.post(endpoint, json={"traffic_split": new_split})
            except Exception as e:
                logger.error(f"Failed to update traffic split: {e}")

    async def _save_metrics(self) -> None:
        """Save current metrics to disk"""

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        metrics_file = self.log_dir / f"metrics_{timestamp}.json"

        # Prepare data for serialization
        data = {
            "timestamp": timestamp,
            "status": self.status.value,
            "runtime_minutes": (datetime.now() - self.start_time).total_seconds() / 60,
            "traffic_split": self.current_traffic_split,
            "metrics": {},
        }

        for variant_name, metrics in self.metrics_history.items():
            if metrics:
                latest = metrics[-1]
                data["metrics"][variant_name] = asdict(latest)
                data["metrics"][variant_name]["timestamp"] = (
                    latest.timestamp.isoformat()
                )

        # Add violations
        data["violations"] = []
        for violation in self.violations[-10:]:  # Last 10 violations
            violation_data = asdict(violation)
            violation_data["timestamp"] = violation.timestamp.isoformat()
            data["violations"].append(violation_data)

        async with aiofiles.open(metrics_file, "w") as f:
            await f.write(json.dumps(data, indent=2))

    async def run(self) -> None:
        """Main canary execution loop"""

        logger.info("Starting canary deployment")
        self.status = CanaryStatus.RAMPING_UP

        try:
            # Collect baseline metrics if control variant specified
            control_variant = self.config.get("promotion", {}).get("control_variant")
            if control_variant:
                logger.info(
                    f"Collecting baseline metrics for control variant: {control_variant}"
                )

                for _ in range(10):  # Collect 10 baseline samples
                    metrics = await self._collect_metrics(control_variant)
                    if metrics:
                        if control_variant not in self.baseline_metrics:
                            self.baseline_metrics[control_variant] = []
                        self.baseline_metrics[control_variant].append(metrics)

                    await asyncio.sleep(30)  # 30 second intervals

            # Main monitoring loop
            self.status = CanaryStatus.MONITORING

            while self.status in [CanaryStatus.MONITORING, CanaryStatus.RAMPING_UP]:
                # Update traffic split
                await self._update_traffic_split()

                # Collect metrics from all variants
                for variant in self.variants:
                    metrics = await self._collect_metrics(variant.name)
                    if metrics:
                        if variant.name not in self.metrics_history:
                            self.metrics_history[variant.name] = []
                        self.metrics_history[variant.name].append(metrics)

                        # Keep only last 100 samples per variant
                        if len(self.metrics_history[variant.name]) > 100:
                            self.metrics_history[variant.name] = self.metrics_history[
                                variant.name
                            ][-100:]

                # Check guards for violations
                new_violations = self._check_guards()
                self.violations.extend(new_violations)

                # Decision logic
                if self._should_revert():
                    logger.warning("Reverting canary due to critical violations")
                    self.status = CanaryStatus.REVERTING
                    break
                elif self._should_promote():
                    logger.info("Promoting canary - success criteria met")
                    self.status = CanaryStatus.PROMOTING
                    break

                # Save current state
                await self._save_metrics()

                # Wait before next collection cycle
                await asyncio.sleep(
                    self.config["monitoring"]["collection_interval_seconds"]
                )

                # Check maximum runtime
                runtime_hours = (
                    datetime.now() - self.start_time
                ).total_seconds() / 3600
                if runtime_hours > self.config["monitoring"]["max_runtime_hours"]:
                    logger.info("Canary reached maximum runtime")
                    break

            # Final status
            if self.status == CanaryStatus.PROMOTING:
                logger.info("✅ Canary deployment successful - promoted to 100%")
                self.status = CanaryStatus.COMPLETED
            elif self.status == CanaryStatus.REVERTING:
                logger.error("❌ Canary deployment failed - reverted")
                self.status = CanaryStatus.FAILED
            else:
                logger.info("⏰ Canary deployment completed - manual decision required")
                self.status = CanaryStatus.COMPLETED

        except Exception as e:
            logger.error(f"Canary deployment failed with error: {e}")
            self.status = CanaryStatus.FAILED

        finally:
            # Final metrics save
            await self._save_metrics()

            # Generate summary report
            await self._generate_summary_report()

    async def _generate_summary_report(self) -> None:
        """Generate final summary report"""

        report_file = (
            self.log_dir
            / f"canary_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        )

        runtime_hours = (datetime.now() - self.start_time).total_seconds() / 3600

        report_lines = [
            "# Canary Deployment Summary",
            "",
            f"**Status**: {self.status.value}",
            f"**Runtime**: {runtime_hours:.2f} hours",
            f"**Start Time**: {self.start_time.isoformat()}",
            f"**End Time**: {datetime.now().isoformat()}",
            "",
            "## Variants",
        ]

        for variant in self.variants:
            metrics = self.metrics_history.get(variant.name, [])
            if metrics:
                latest = metrics[-1]
                report_lines.extend(
                    [
                        "",
                        f"### {variant.name}",
                        f"- **Traffic**: {self.current_traffic_split.get(variant.name, 0):.1%}",
                        f"- **Utility**: {latest.utility_mean:.3f} ± {latest.utility_std:.3f}",
                        f"- **Success Rate**: {latest.success_rate:.1%}",
                        f"- **P95 Latency**: {latest.latency_p95_ms:.0f}ms",
                        f"- **Error Rate**: {latest.error_rate:.3%}",
                    ]
                )

                if latest.chain_efficiency is not None:
                    report_lines.append(
                        f"- **Chain Efficiency**: {latest.chain_efficiency:.3f}"
                    )

                if latest.memory_queries_per_puzzle is not None:
                    report_lines.extend(
                        [
                            f"- **Memory Queries/Puzzle**: {latest.memory_queries_per_puzzle:.2f}",
                            f"- **Memory Hit Rate**: {latest.memory_hit_rate:.1%}",
                        ]
                    )

                if latest.option_success_rate is not None:
                    report_lines.extend(
                        [
                            f"- **Option Success Rate**: {latest.option_success_rate:.1%}",
                            f"- **Option Abort Rate**: {latest.option_abort_rate:.1%}",
                        ]
                    )

        # Violations summary
        report_lines.extend(
            [
                "",
                "## Guard Violations",
                f"- **Total**: {len(self.violations)}",
            ]
        )

        critical_violations = [v for v in self.violations if v.severity == "critical"]
        if critical_violations:
            report_lines.append(f"- **Critical**: {len(critical_violations)}")

            for violation in critical_violations[-5:]:  # Last 5 critical
                report_lines.append(
                    f"  - {violation.timestamp.strftime('%H:%M')} {violation.variant}: {violation.details}"
                )

        async with aiofiles.open(report_file, "w") as f:
            await f.write("\n".join(report_lines))

        logger.info(f"Summary report saved to {report_file}")


async def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Enhanced Online Canary Testing for V7/V8"
    )
    parser.add_argument("--config", required=True, help="Canary configuration file")
    parser.add_argument(
        "--dry-run", action="store_true", help="Dry run mode (no traffic changes)"
    )

    args = parser.parse_args()

    controller = CanaryController(args.config)

    if args.dry_run:
        logger.info("Running in dry-run mode - no traffic changes will be made")
        # Override traffic control for dry run
        controller.config["traffic_control"] = {
            "endpoint": "http://localhost:8080/dry-run"
        }

    await controller.run()


if __name__ == "__main__":
    asyncio.run(main())
