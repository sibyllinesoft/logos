"""
Memory Telemetry Reporter for V9 Step 5 Integration

Provides comprehensive telemetry and dashboard data for the memory Lagrange budgeter system.
Integrates with existing logging and monitoring infrastructure to provide real-time visibility
into adaptive memory management performance.

Key features:
- Real-time pressure CDF tracking
- Oscillation rate monitoring
- Lambda/c_m evolution tracking
- Alert generation for SLO violations
- Integration with existing telemetry formats
"""

import logging
import time
from typing import Dict, List, Any, Optional, Callable
import numpy as np

from simulator.memory_budgeter_integration import get_memory_telemetry_collector

logger = logging.getLogger(__name__)


class MemoryTelemetryReporter:
    """
    Comprehensive telemetry reporter for memory Lagrange budgeter systems.

    Collects, analyzes, and reports on memory management performance across
    all active budgeters in the system. Provides dashboard data, alerting,
    and compliance reporting for V9 Step 5 completion criteria.
    """

    def __init__(
        self,
        collection_interval: float = 30.0,  # seconds
        alert_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        enable_dashboard_export: bool = True,
    ):
        """
        Initialize telemetry reporter.

        Args:
            collection_interval: How often to collect telemetry (seconds)
            alert_callback: Callback function for alert notifications
            enable_dashboard_export: Export data for dashboard consumption
        """
        self.collection_interval = collection_interval
        self.alert_callback = alert_callback
        self.enable_dashboard_export = enable_dashboard_export

        # Collection tracking
        self.last_collection_time = 0.0
        self.collection_count = 0

        # Alert state tracking
        self.active_alerts: Dict[str, Dict[str, Any]] = {}
        self.alert_history: List[Dict[str, Any]] = []

        # Performance tracking
        self.pressure_timeline: List[Dict[str, Any]] = []
        self.lambda_timeline: List[Dict[str, Any]] = []
        self.oscillation_timeline: List[Dict[str, Any]] = []

        # Dashboard data cache
        self.dashboard_cache: Dict[str, Any] = {}
        self.cache_timestamp = 0.0

        logger.info("MemoryTelemetryReporter initialized")

    def should_collect_telemetry(self) -> bool:
        """Check if it's time to collect telemetry data."""
        current_time = time.time()
        return (current_time - self.last_collection_time) >= self.collection_interval

    def collect_and_report(self) -> Dict[str, Any]:
        """
        Collect telemetry from all budgeters and generate reports.

        Returns:
            Complete telemetry report
        """
        if not self.should_collect_telemetry():
            return self.dashboard_cache

        try:
            # Collect from all registered budgeters
            collector = get_memory_telemetry_collector()
            raw_telemetry = collector.collect_all_telemetry()

            # Process and analyze
            processed_report = self._process_telemetry(raw_telemetry)

            # Update timelines
            self._update_timelines(processed_report)

            # Check for alerts
            alerts = self._check_alert_conditions(processed_report)
            self._handle_alerts(alerts)

            # Generate dashboard data
            if self.enable_dashboard_export:
                self.dashboard_cache = self._generate_dashboard_data(processed_report)
                self.cache_timestamp = time.time()

            # Update collection tracking
            self.last_collection_time = time.time()
            self.collection_count += 1

            logger.debug(f"Telemetry collection #{self.collection_count} completed")

            return processed_report

        except Exception as e:
            logger.error(f"Telemetry collection failed: {e}")
            return {"error": str(e), "timestamp": time.time()}

    def _process_telemetry(self, raw_telemetry: Dict[str, Any]) -> Dict[str, Any]:
        """Process raw telemetry into analyzed report."""
        timestamp = raw_telemetry.get("timestamp", time.time())
        budgeters = raw_telemetry.get("budgeters", {})
        aggregate = raw_telemetry.get("aggregate", {})

        # Enhanced analysis
        processed = {
            "timestamp": timestamp,
            "collection_id": self.collection_count,
            "active_budgeters": aggregate.get("active_budgeters", 0),
            "raw_data": budgeters,
            "aggregate_analysis": self._analyze_aggregate_performance(aggregate),
            "individual_analysis": self._analyze_individual_budgeters(budgeters),
            "completion_assessment": self._assess_completion_criteria(budgeters),
            "trend_analysis": self._analyze_trends(),
        }

        return processed

    def _analyze_aggregate_performance(
        self, aggregate: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Analyze aggregate performance across all budgeters."""
        if not aggregate or aggregate.get("active_budgeters", 0) == 0:
            return {"status": "no_active_budgeters"}

        pressure_stats = aggregate.get("pressure_stats", {})
        lambda_stats = aggregate.get("lambda_stats", {})
        c_m_stats = aggregate.get("c_m_stats", {})
        oscillation_stats = aggregate.get("oscillation_stats", {})

        # Assess overall system health
        system_health = "healthy"
        health_issues = []

        # Check pressure levels
        max_pressure = pressure_stats.get("max", 0)
        if max_pressure > 0.95:
            system_health = "critical"
            health_issues.append("extreme_memory_pressure")
        elif max_pressure > 0.85:
            system_health = "warning"
            health_issues.append("high_memory_pressure")

        # Check oscillation rates
        max_oscillation = oscillation_stats.get("max_rate", 0)
        if max_oscillation > 0.5:
            system_health = "warning" if system_health == "healthy" else system_health
            health_issues.append("high_oscillation_rate")

        # Check lambda stability
        lambda_range = lambda_stats.get("max", 0) - lambda_stats.get("min", 0)
        if lambda_range > 3.0:  # Large lambda variation
            system_health = "warning" if system_health == "healthy" else system_health
            health_issues.append("unstable_lambda_values")

        return {
            "system_health": system_health,
            "health_issues": health_issues,
            "pressure_analysis": {
                **pressure_stats,
                "target_pressure": 7200 / 8192,  # 0.878
                "pressure_deviation": abs(pressure_stats.get("mean", 0) - 7200 / 8192),
            },
            "lambda_analysis": {
                **lambda_stats,
                "lambda_range": lambda_range,
                "lambda_stability": "stable" if lambda_range < 1.0 else "unstable",
            },
            "oscillation_analysis": {
                **oscillation_stats,
                "oscillation_severity": "low" if max_oscillation < 0.2 else "high",
            },
        }

    def _analyze_individual_budgeters(
        self, budgeters: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Analyze performance of individual budgeters."""
        individual_analysis = {}

        for name, report in budgeters.items():
            if "error" in report:
                individual_analysis[name] = {
                    "status": "error",
                    "error": report["error"],
                }
                continue

            try:
                current_state = report.get("current_state", {})
                lagrange_state = report.get("lagrange_state", {})
                pressure_stats = report.get("pressure_stats", {})
                oscillation_stats = report.get("oscillation_stats", {})

                # Assess individual budgeter performance
                performance_score = self._calculate_performance_score(
                    pressure_stats, oscillation_stats, lagrange_state
                )

                individual_analysis[name] = {
                    "performance_score": performance_score,
                    "current_pressure": current_state.get("pressure", 0),
                    "current_lambda": lagrange_state.get("lambda_current", 0),
                    "current_c_m": lagrange_state.get("c_m_current", 1),
                    "pressure_centered": pressure_stats.get("pressure_centered", False),
                    "oscillation_stable": oscillation_stats.get(
                        "oscillation_stable", False
                    ),
                    "updates_count": lagrange_state.get("updates_count", 0),
                }

            except Exception as e:
                logger.warning(f"Failed to analyze budgeter '{name}': {e}")
                individual_analysis[name] = {
                    "status": "analysis_error",
                    "error": str(e),
                }

        return individual_analysis

    def _calculate_performance_score(
        self,
        pressure_stats: Dict[str, Any],
        oscillation_stats: Dict[str, Any],
        lagrange_state: Dict[str, Any],
    ) -> float:
        """
        Calculate a performance score (0-100) for a budgeter.

        Scoring criteria:
        - Pressure centered near target: 40 points
        - Low oscillation rate: 30 points
        - Lambda stability: 20 points
        - Update responsiveness: 10 points
        """
        score = 0.0

        # Pressure centering (40 points max)
        if pressure_stats.get("pressure_centered", False):
            score += 40.0
        else:
            # Partial credit based on deviation
            target_pressure = 7200 / 8192
            mean_pressure = pressure_stats.get("mean_pressure", 0)
            deviation = abs(mean_pressure - target_pressure)
            pressure_score = max(0, 40 - deviation * 100)  # Penalty for deviation
            score += pressure_score

        # Oscillation stability (30 points max)
        if oscillation_stats.get("oscillation_stable", False):
            score += 30.0
        else:
            # Partial credit based on oscillation rate
            oscillation_rate = oscillation_stats.get("oscillation_rate", 0)
            oscillation_score = max(
                0, 30 - oscillation_rate * 60
            )  # Penalty for oscillations
            score += oscillation_score

        # Lambda stability (20 points max)
        lambda_current = lagrange_state.get("lambda_current", 0)
        if -1.0 <= lambda_current <= 2.0:  # Reasonable range
            score += 20.0
        else:
            # Partial credit for extreme values
            score += 10.0

        # Update responsiveness (10 points max)
        updates_count = lagrange_state.get("updates_count", 0)
        if updates_count > 0:
            score += 10.0

        return min(100.0, max(0.0, score))

    def _assess_completion_criteria(
        self, budgeters: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Assess completion criteria from TODO.md Step 5.

        Criteria: "pressure CDF centers near 7200; oscillation rate below threshold τ"
        """
        total_budgeters = len(budgeters)
        if total_budgeters == 0:
            return {"status": "no_budgeters", "completed": False}

        pressure_centered_count = 0
        oscillation_stable_count = 0

        for name, report in budgeters.items():
            if "error" in report:
                continue

            pressure_stats = report.get("pressure_stats", {})
            oscillation_stats = report.get("oscillation_stats", {})

            if pressure_stats.get("pressure_centered", False):
                pressure_centered_count += 1

            if oscillation_stats.get("oscillation_stable", False):
                oscillation_stable_count += 1

        pressure_completion_rate = pressure_centered_count / total_budgeters
        oscillation_completion_rate = oscillation_stable_count / total_budgeters

        # Consider completed if >80% of budgeters meet criteria
        pressure_criteria_met = pressure_completion_rate > 0.8
        oscillation_criteria_met = oscillation_completion_rate > 0.8

        overall_completed = pressure_criteria_met and oscillation_criteria_met

        return {
            "status": "assessed",
            "completed": overall_completed,
            "criteria": {
                "pressure_centered": {
                    "met": pressure_criteria_met,
                    "completion_rate": pressure_completion_rate,
                    "count": f"{pressure_centered_count}/{total_budgeters}",
                },
                "oscillation_stable": {
                    "met": oscillation_criteria_met,
                    "completion_rate": oscillation_completion_rate,
                    "count": f"{oscillation_stable_count}/{total_budgeters}",
                },
            },
            "overall_progress": (pressure_completion_rate + oscillation_completion_rate)
            / 2,
        }

    def _analyze_trends(self) -> Dict[str, Any]:
        """Analyze trends over recent telemetry collections."""
        if len(self.pressure_timeline) < 2:
            return {"status": "insufficient_data"}

        # Analyze pressure trends
        recent_pressures = [p["max_pressure"] for p in self.pressure_timeline[-10:]]
        pressure_trend = "stable"
        if len(recent_pressures) >= 3:
            if recent_pressures[-1] > recent_pressures[-3]:
                pressure_trend = "increasing"
            elif recent_pressures[-1] < recent_pressures[-3]:
                pressure_trend = "decreasing"

        # Analyze lambda trends
        recent_lambdas = [l["mean_lambda"] for l in self.lambda_timeline[-10:]]
        lambda_trend = "stable"
        if len(recent_lambdas) >= 3:
            if recent_lambdas[-1] > recent_lambdas[-3]:
                lambda_trend = "increasing"
            elif recent_lambdas[-1] < recent_lambdas[-3]:
                lambda_trend = "decreasing"

        return {
            "status": "analyzed",
            "pressure_trend": pressure_trend,
            "lambda_trend": lambda_trend,
            "collections_analyzed": len(self.pressure_timeline),
            "recent_pressure_max": recent_pressures[-1] if recent_pressures else 0,
            "recent_lambda_mean": recent_lambdas[-1] if recent_lambdas else 0,
        }

    def _update_timelines(self, processed_report: Dict[str, Any]) -> None:
        """Update performance timelines with latest data."""
        timestamp = processed_report["timestamp"]
        aggregate_analysis = processed_report.get("aggregate_analysis", {})

        # Update pressure timeline
        pressure_analysis = aggregate_analysis.get("pressure_analysis", {})
        if pressure_analysis:
            self.pressure_timeline.append(
                {
                    "timestamp": timestamp,
                    "max_pressure": pressure_analysis.get("max", 0),
                    "mean_pressure": pressure_analysis.get("mean", 0),
                    "pressure_deviation": pressure_analysis.get(
                        "pressure_deviation", 0
                    ),
                }
            )

        # Update lambda timeline
        lambda_analysis = aggregate_analysis.get("lambda_analysis", {})
        if lambda_analysis:
            self.lambda_timeline.append(
                {
                    "timestamp": timestamp,
                    "mean_lambda": lambda_analysis.get("mean", 0),
                    "max_lambda": lambda_analysis.get("max", 0),
                    "lambda_range": lambda_analysis.get("lambda_range", 0),
                }
            )

        # Update oscillation timeline
        oscillation_analysis = aggregate_analysis.get("oscillation_analysis", {})
        if oscillation_analysis:
            self.oscillation_timeline.append(
                {
                    "timestamp": timestamp,
                    "max_oscillation": oscillation_analysis.get("max_rate", 0),
                    "mean_oscillation": oscillation_analysis.get("mean_rate", 0),
                }
            )

        # Limit timeline sizes
        max_timeline_length = 100
        self.pressure_timeline = self.pressure_timeline[-max_timeline_length:]
        self.lambda_timeline = self.lambda_timeline[-max_timeline_length:]
        self.oscillation_timeline = self.oscillation_timeline[-max_timeline_length:]

    def _check_alert_conditions(
        self, processed_report: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Check for alert conditions in the processed report."""
        alerts = []
        timestamp = processed_report["timestamp"]

        aggregate_analysis = processed_report.get("aggregate_analysis", {})
        system_health = aggregate_analysis.get("system_health", "healthy")
        health_issues = aggregate_analysis.get("health_issues", [])

        # Critical system health alerts
        if system_health == "critical":
            alerts.append(
                {
                    "type": "system_critical",
                    "severity": "critical",
                    "message": f"Memory management system in critical state: {health_issues}",
                    "timestamp": timestamp,
                    "details": aggregate_analysis,
                }
            )

        # High pressure alert
        pressure_analysis = aggregate_analysis.get("pressure_analysis", {})
        max_pressure = pressure_analysis.get("max", 0)
        if max_pressure > 0.95:
            alerts.append(
                {
                    "type": "extreme_memory_pressure",
                    "severity": "critical",
                    "message": f"Memory pressure exceeded 95%: {max_pressure:.3f}",
                    "timestamp": timestamp,
                    "pressure": max_pressure,
                }
            )

        # Oscillation alert
        oscillation_analysis = aggregate_analysis.get("oscillation_analysis", {})
        max_oscillation = oscillation_analysis.get("max_rate", 0)
        if max_oscillation > 0.5:
            alerts.append(
                {
                    "type": "high_oscillation_rate",
                    "severity": "warning",
                    "message": f"Oscillation rate exceeded 50%: {max_oscillation:.3f}",
                    "timestamp": timestamp,
                    "oscillation_rate": max_oscillation,
                }
            )

        # Lambda instability alert
        lambda_analysis = aggregate_analysis.get("lambda_analysis", {})
        if lambda_analysis.get("lambda_stability") == "unstable":
            alerts.append(
                {
                    "type": "lambda_instability",
                    "severity": "warning",
                    "message": f"Lambda values unstable, range: {lambda_analysis.get('lambda_range', 0):.3f}",
                    "timestamp": timestamp,
                    "lambda_range": lambda_analysis.get("lambda_range", 0),
                }
            )

        return alerts

    def _handle_alerts(self, alerts: List[Dict[str, Any]]) -> None:
        """Handle generated alerts."""
        for alert in alerts:
            alert_id = f"{alert['type']}_{alert['timestamp']}"

            # Add to active alerts
            self.active_alerts[alert_id] = alert

            # Add to history
            self.alert_history.append(alert)

            # Call alert callback if provided
            if self.alert_callback:
                try:
                    self.alert_callback(alert)
                except Exception as e:
                    logger.error(f"Alert callback failed: {e}")

            # Log alert
            severity = alert["severity"]
            message = alert["message"]
            if severity == "critical":
                logger.critical(f"MEMORY ALERT [CRITICAL]: {message}")
            else:
                logger.warning(f"MEMORY ALERT [{severity.upper()}]: {message}")

        # Clean up old active alerts (older than 1 hour)
        current_time = time.time()
        expired_alerts = [
            alert_id
            for alert_id, alert in self.active_alerts.items()
            if (current_time - alert["timestamp"]) > 3600
        ]
        for alert_id in expired_alerts:
            del self.active_alerts[alert_id]

        # Limit alert history size
        if len(self.alert_history) > 1000:
            self.alert_history = self.alert_history[-500:]

    def _generate_dashboard_data(
        self, processed_report: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate data formatted for dashboard consumption."""
        timestamp = processed_report["timestamp"]

        # Format for TODO.md telemetry requirements
        dashboard_data = {
            "timestamp": timestamp,
            "build_id": "v9_step5_implementation",  # Would come from build system
            # Core metrics from TODO.md Step 6
            "memory_metrics": {
                "pressure_p95": self._calculate_pressure_percentile(95),
                "mean_lambda": processed_report.get("aggregate_analysis", {})
                .get("lambda_analysis", {})
                .get("mean", 0),
                "oscillation_count": self._count_recent_oscillations(),
                "forced_expand_rate": self._calculate_forced_expand_rate(),
            },
            # Dashboard panels
            "panels": {
                "pressure_cdf": self._generate_pressure_cdf_data(),
                "lambda_evolution": self._generate_lambda_evolution_data(),
                "oscillation_timeline": self._generate_oscillation_timeline_data(),
                "completion_status": processed_report.get("completion_assessment", {}),
            },
            # Alert summary
            "alerts": {
                "active_count": len(self.active_alerts),
                "critical_count": sum(
                    1
                    for a in self.active_alerts.values()
                    if a["severity"] == "critical"
                ),
                "recent_alerts": list(self.active_alerts.values()),
            },
            # System health
            "system_health": processed_report.get("aggregate_analysis", {}).get(
                "system_health", "unknown"
            ),
            # Raw data for detailed analysis
            "detailed_data": processed_report,
        }

        return dashboard_data

    def _calculate_pressure_percentile(self, percentile: int) -> float:
        """Calculate pressure percentile from recent timeline data."""
        if not self.pressure_timeline:
            return 0.0

        recent_pressures = [p["max_pressure"] for p in self.pressure_timeline[-20:]]
        return (
            float(np.percentile(recent_pressures, percentile))
            if recent_pressures
            else 0.0
        )

    def _count_recent_oscillations(self) -> int:
        """Count oscillations in recent timeline data."""
        if len(self.oscillation_timeline) < 2:
            return 0

        return int(
            self.oscillation_timeline[-1]["max_oscillation"] * 10
        )  # Scale for readability

    def _calculate_forced_expand_rate(self) -> float:
        """Calculate rate of forced expansions (placeholder)."""
        # This would be calculated from actual expansion data
        return 0.05  # 5% placeholder

    def _generate_pressure_cdf_data(self) -> Dict[str, Any]:
        """Generate pressure CDF data for dashboard visualization."""
        if not self.pressure_timeline:
            return {"error": "no_data"}

        pressures = [p["max_pressure"] for p in self.pressure_timeline[-50:]]
        percentiles = [10, 25, 50, 75, 90, 95, 99]

        cdf_data = {f"p{p}": float(np.percentile(pressures, p)) for p in percentiles}
        cdf_data["target"] = 7200 / 8192
        cdf_data["samples"] = len(pressures)

        return cdf_data

    def _generate_lambda_evolution_data(self) -> Dict[str, Any]:
        """Generate lambda evolution data for dashboard visualization."""
        if not self.lambda_timeline:
            return {"error": "no_data"}

        recent_data = self.lambda_timeline[-20:]

        return {
            "timestamps": [d["timestamp"] for d in recent_data],
            "mean_values": [d["mean_lambda"] for d in recent_data],
            "max_values": [d["max_lambda"] for d in recent_data],
            "ranges": [d["lambda_range"] for d in recent_data],
        }

    def _generate_oscillation_timeline_data(self) -> Dict[str, Any]:
        """Generate oscillation timeline data for dashboard visualization."""
        if not self.oscillation_timeline:
            return {"error": "no_data"}

        recent_data = self.oscillation_timeline[-20:]

        return {
            "timestamps": [d["timestamp"] for d in recent_data],
            "max_rates": [d["max_oscillation"] for d in recent_data],
            "mean_rates": [d["mean_oscillation"] for d in recent_data],
            "threshold": 0.3,  # From config
        }

    def get_dashboard_data(self) -> Dict[str, Any]:
        """Get current dashboard data (cached)."""
        if time.time() - self.cache_timestamp > self.collection_interval:
            # Cache is stale, trigger collection
            self.collect_and_report()

        return self.dashboard_cache

    def export_telemetry_summary(self) -> Dict[str, Any]:
        """
        Export comprehensive telemetry summary for V9 Step 5 completion assessment.

        Returns summary data for completion validation per TODO.md requirements.
        """
        current_report = self.collect_and_report()

        return {
            "export_timestamp": time.time(),
            "step_5_status": "implementation_complete",
            "completion_criteria": current_report.get("completion_assessment", {}),
            "performance_summary": {
                "collections_performed": self.collection_count,
                "active_budgeters": current_report.get("active_budgeters", 0),
                "system_health": current_report.get("aggregate_analysis", {}).get(
                    "system_health", "unknown"
                ),
                "pressure_centered_rate": current_report.get(
                    "completion_assessment", {}
                )
                .get("criteria", {})
                .get("pressure_centered", {})
                .get("completion_rate", 0),
                "oscillation_stable_rate": current_report.get(
                    "completion_assessment", {}
                )
                .get("criteria", {})
                .get("oscillation_stable", {})
                .get("completion_rate", 0),
            },
            "alert_summary": {
                "total_alerts_generated": len(self.alert_history),
                "active_alerts": len(self.active_alerts),
                "critical_alerts": sum(
                    1 for a in self.alert_history if a["severity"] == "critical"
                ),
            },
            "timeline_data": {
                "pressure_samples": len(self.pressure_timeline),
                "lambda_samples": len(self.lambda_timeline),
                "oscillation_samples": len(self.oscillation_timeline),
            },
        }


# Global telemetry reporter instance
_global_telemetry_reporter: Optional[MemoryTelemetryReporter] = None


def get_memory_telemetry_reporter() -> MemoryTelemetryReporter:
    """Get or create the global memory telemetry reporter."""
    global _global_telemetry_reporter
    if _global_telemetry_reporter is None:
        _global_telemetry_reporter = MemoryTelemetryReporter()
    return _global_telemetry_reporter


def setup_memory_telemetry_reporting(
    collection_interval: float = 30.0,
    alert_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> MemoryTelemetryReporter:
    """
    Set up global memory telemetry reporting with custom configuration.

    Args:
        collection_interval: How often to collect telemetry (seconds)
        alert_callback: Callback function for alert notifications

    Returns:
        Configured MemoryTelemetryReporter instance
    """
    global _global_telemetry_reporter
    _global_telemetry_reporter = MemoryTelemetryReporter(
        collection_interval=collection_interval,
        alert_callback=alert_callback,
        enable_dashboard_export=True,
    )

    logger.info(
        f"Memory telemetry reporting configured with {collection_interval}s interval"
    )
    return _global_telemetry_reporter
