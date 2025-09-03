#!/usr/bin/env python3
"""
V9 P4 Real-time Canary Monitor - Production Dashboard

Real-time monitoring dashboard for 24h P4 canary testing with:

- Live performance metrics and trending
- Safety violation alerts and hard stop triggers
- Statistical significance tracking for promotion criteria
- Thompson sampling optimization visualization
- Automated alerting system for critical events

Usage:
    python scripts/v9_P4_realtime_monitor.py --canary-dir artifacts/canary/P4 --refresh 5
"""

import json
import os
import time
import argparse
import math
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
from collections import defaultdict, deque
from dataclasses import dataclass
import logging

# Statistical libraries for real-time analysis
try:
    import numpy as np
    import scipy.stats as stats

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# Terminal formatting
try:
    import colorama
    from colorama import Fore, Back, Style

    colorama.init()
    HAS_COLOR = True
except ImportError:
    HAS_COLOR = False

    # Fallback color codes
    class Fore:
        RED = GREEN = YELLOW = BLUE = CYAN = MAGENTA = WHITE = RESET = ""

    class Back:
        RED = GREEN = YELLOW = BLUE = CYAN = MAGENTA = WHITE = RESET = ""

    class Style:
        BRIGHT = DIM = RESET_ALL = ""


@dataclass
class RealTimeMetrics:
    """Real-time metrics for a canary arm."""

    arm_name: str
    timestamp: float

    # Performance metrics
    requests_total: int = 0
    requests_1min: int = 0
    requests_5min: int = 0

    success_rate_total: float = 0.0
    success_rate_1min: float = 0.0
    success_rate_5min: float = 0.0

    utility_mean: float = 0.0
    utility_trend_5min: float = 0.0  # Slope of recent utility trend
    utility_p95: float = 0.0

    latency_mean: float = 0.0
    latency_p95: float = 0.0
    latency_trend_5min: float = 0.0

    tokens_mean: float = 0.0
    tokens_reduction_vs_baseline: float = 0.0

    # Safety metrics
    rollback_rate: float = 0.0
    dominance_violations: int = 0
    calibration_ece: float = 0.0

    # Statistical metrics
    traffic_share: float = 0.0
    confidence_interval: Tuple[float, float] = (0.0, 1.0)
    thompson_alpha: float = 1.0
    thompson_beta: float = 1.0

    # Alerts
    alert_level: str = "normal"  # normal, warning, critical, fatal
    active_alerts: List[str] = None

    def __post_init__(self):
        if self.active_alerts is None:
            self.active_alerts = []


@dataclass
class PromotionCriteria:
    """Promotion criteria tracking."""

    arm_name: str
    timestamp: float

    # Statistical validation
    uplift_mean: float = 0.0
    uplift_confidence_lower: float = 0.0
    uplift_confidence_upper: float = 0.0
    prob_positive: float = 0.5

    # Criteria status
    meets_uplift_threshold: bool = False  # ≥5%
    meets_confidence_threshold: bool = False  # P(ΔU>0) ≥ 0.99
    meets_safety_requirements: bool = True

    # Overall promotion status
    promotion_ready: bool = False
    estimated_time_to_promotion: Optional[float] = None  # hours


class RealTimeCanaryMonitor:
    """Real-time monitoring system for P4 canary testing."""

    def __init__(self, canary_dir: str, refresh_seconds: float = 5.0):
        """
        Initialize real-time monitor.

        Args:
            canary_dir: Directory containing canary results and logs
            refresh_seconds: Dashboard refresh interval
        """
        self.canary_dir = Path(canary_dir)
        self.refresh_seconds = refresh_seconds

        # Data tracking
        self.arm_metrics = {}  # arm_name -> RealTimeMetrics
        self.promotion_status = {}  # arm_name -> PromotionCriteria
        self.alert_history = deque(maxlen=1000)
        self.performance_history = defaultdict(
            lambda: deque(maxlen=300)
        )  # 5min at 1s resolution

        # File watching
        self.file_positions = {}
        self.last_file_scan = 0

        # Alert system
        self.alert_thresholds = {
            "dominance_violations": 0,  # Zero tolerance
            "rollback_rate_warning": 0.002,  # 0.2% warning
            "rollback_rate_critical": 0.005,  # 0.5% critical
            "ece_drift_warning": 0.003,  # 0.3% warning vs baseline
            "ece_drift_critical": 0.005,  # 0.5% critical vs baseline
            "utility_drop_warning": -0.01,  # -1% warning
            "utility_drop_critical": -0.02,  # -2% critical
            "latency_spike_warning": 2.0,  # 2x baseline warning
            "latency_spike_critical": 3.0,  # 3x baseline critical
        }

        # Statistics tracking
        self.baseline_metrics = None  # A0 baseline for comparison
        self.request_timeline = deque(maxlen=10000)  # Last 10k requests for analysis

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        self.logger.info(f"Real-time monitor initialized for: {self.canary_dir}")

    def scan_canary_files(self) -> Dict[str, int]:
        """Scan canary directory for result files and return new entries count."""
        current_time = time.time()

        # Don't scan too frequently
        if current_time - self.last_file_scan < 1.0:
            return {}

        self.last_file_scan = current_time
        new_entries = {}

        # Find all result files
        result_files = list(self.canary_dir.glob("P4_canary_results_*.jsonl"))

        for file_path in result_files:
            if not file_path.exists():
                continue

            file_key = str(file_path)

            # Track file position for incremental reading
            if file_key not in self.file_positions:
                # For new files, start from beginning but mark position
                with open(file_path, "r") as f:
                    f.seek(0, 2)  # Seek to end to get file size
                    file_size = f.tell()
                    f.seek(0, 0)  # Back to beginning

                    # If file is small, read from beginning; if large, start from end
                    if file_size < 10 * 1024 * 1024:  # 10MB
                        self.file_positions[file_key] = 0
                    else:
                        self.file_positions[file_key] = file_size

            # Read new entries from file
            entries_read = self._read_new_entries(file_path)
            if entries_read > 0:
                new_entries[file_path.name] = entries_read

        return new_entries

    def _read_new_entries(self, file_path: Path) -> int:
        """Read new entries from a canary results file."""
        file_key = str(file_path)
        entries_read = 0

        try:
            with open(file_path, "r") as f:
                # Seek to last position
                f.seek(self.file_positions.get(file_key, 0))

                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            entry = json.loads(line)
                            self._process_entry(entry)
                            entries_read += 1
                        except (json.JSONDecodeError, ValueError) as e:
                            self.logger.warning(f"Failed to parse entry: {e}")

                # Update file position
                self.file_positions[file_key] = f.tell()

        except (IOError, OSError) as e:
            self.logger.error(f"Error reading file {file_path}: {e}")

        return entries_read

    def _process_entry(self, entry: Dict[str, Any]):
        """Process a single entry from canary results."""
        entry_type = entry.get("type", "unknown")

        if entry_type == "request_result":
            self._process_request_result(entry)
        elif entry_type == "metadata":
            self._process_metadata(entry)
        elif entry_type == "final_statistics":
            self._process_final_statistics(entry)

    def _process_request_result(self, entry: Dict[str, Any]):
        """Process individual request result for real-time metrics."""
        arm_name = entry.get("arm_name")
        if not arm_name:
            return

        timestamp = entry.get("timestamp", time.time())
        success = entry.get("success", False)
        utility = entry.get("utility_score", 0.0)
        latency = entry.get("response_time_ms", 0.0)
        tokens = entry.get("token_count", 0)
        rollback = entry.get("rollback_triggered", False)
        dominance = entry.get("dominance_score", 0.0)
        calibration_ece = entry.get("calibration_ece", 0.0)

        # Add to timeline for trend analysis
        self.request_timeline.append(
            {
                "timestamp": timestamp,
                "arm_name": arm_name,
                "success": success,
                "utility": utility,
                "latency": latency,
                "tokens": tokens,
                "rollback": rollback,
                "dominance": dominance,
                "ece": calibration_ece,
            }
        )

        # Update performance history
        self.performance_history[f"{arm_name}_utility"].append((timestamp, utility))
        self.performance_history[f"{arm_name}_latency"].append((timestamp, latency))
        self.performance_history[f"{arm_name}_success"].append(
            (timestamp, 1.0 if success else 0.0)
        )

    def _process_metadata(self, entry: Dict[str, Any]):
        """Process metadata entry."""
        self.logger.debug(
            f"Processing metadata entry: {len(entry.get('arms', []))} arms"
        )

    def _process_final_statistics(self, entry: Dict[str, Any]):
        """Process final statistics entry."""
        self.logger.info("Processing final canary statistics")

    def compute_real_time_metrics(self) -> Dict[str, RealTimeMetrics]:
        """Compute real-time metrics for all arms based on recent data."""
        current_time = time.time()
        metrics = {}

        # Get requests from different time windows
        requests_1min = self._filter_requests_by_time(current_time - 60)
        requests_5min = self._filter_requests_by_time(current_time - 300)
        requests_total = list(self.request_timeline)

        # Group by arm
        arm_requests = defaultdict(lambda: {"1min": [], "5min": [], "total": []})

        for req in requests_1min:
            arm_requests[req["arm_name"]]["1min"].append(req)
        for req in requests_5min:
            arm_requests[req["arm_name"]]["5min"].append(req)
        for req in requests_total:
            arm_requests[req["arm_name"]]["total"].append(req)

        # Compute metrics for each arm
        for arm_name, requests in arm_requests.items():
            metrics[arm_name] = self._compute_arm_metrics(
                arm_name, requests, current_time
            )

        # Update baseline reference
        if "A0" in metrics:
            self.baseline_metrics = metrics["A0"]

        # Check for alerts
        self._check_alerts(metrics)

        return metrics

    def _filter_requests_by_time(self, cutoff_time: float) -> List[Dict[str, Any]]:
        """Filter requests to those after cutoff_time."""
        return [req for req in self.request_timeline if req["timestamp"] >= cutoff_time]

    def _compute_arm_metrics(
        self, arm_name: str, requests: Dict[str, List], timestamp: float
    ) -> RealTimeMetrics:
        """Compute real-time metrics for a single arm."""

        def safe_mean(values):
            return sum(values) / len(values) if values else 0.0

        def safe_percentile(values, percentile):
            if not values:
                return 0.0
            sorted_values = sorted(values)
            index = int(len(sorted_values) * percentile / 100.0)
            return sorted_values[min(index, len(sorted_values) - 1)]

        # Extract data for different time windows
        total_reqs = requests["total"]
        min1_reqs = requests["1min"]
        min5_reqs = requests["5min"]

        # Basic counts
        requests_total = len(total_reqs)
        requests_1min = len(min1_reqs)
        requests_5min = len(min5_reqs)

        # Success rates
        if total_reqs:
            success_rate_total = safe_mean([r["success"] for r in total_reqs])
        else:
            success_rate_total = 0.0

        if min1_reqs:
            success_rate_1min = safe_mean([r["success"] for r in min1_reqs])
        else:
            success_rate_1min = 0.0

        if min5_reqs:
            success_rate_5min = safe_mean([r["success"] for r in min5_reqs])
        else:
            success_rate_5min = 0.0

        # Utility metrics
        successful_total = [r for r in total_reqs if r["success"]]
        successful_5min = [r for r in min5_reqs if r["success"]]

        if successful_total:
            utility_values = [r["utility"] for r in successful_total]
            utility_mean = safe_mean(utility_values)
            utility_p95 = safe_percentile(utility_values, 95)
        else:
            utility_mean = utility_p95 = 0.0

        # Utility trend (5-minute slope)
        if len(successful_5min) >= 10:
            utility_trend_5min = self._compute_trend(
                [r["utility"] for r in successful_5min]
            )
        else:
            utility_trend_5min = 0.0

        # Latency metrics
        if successful_total:
            latency_values = [r["latency"] for r in successful_total]
            latency_mean = safe_mean(latency_values)
            latency_p95 = safe_percentile(latency_values, 95)
        else:
            latency_mean = latency_p95 = 0.0

        # Latency trend
        if len(successful_5min) >= 10:
            latency_trend_5min = self._compute_trend(
                [r["latency"] for r in successful_5min]
            )
        else:
            latency_trend_5min = 0.0

        # Token metrics
        if successful_total:
            tokens_mean = safe_mean([r["tokens"] for r in successful_total])
        else:
            tokens_mean = 0.0

        # Token reduction vs baseline
        tokens_reduction_vs_baseline = 0.0
        if self.baseline_metrics and self.baseline_metrics.tokens_mean > 0:
            tokens_reduction_vs_baseline = (
                self.baseline_metrics.tokens_mean - tokens_mean
            ) / self.baseline_metrics.tokens_mean

        # Safety metrics
        if total_reqs:
            rollback_rate = safe_mean([r["rollback"] for r in total_reqs])
            dominance_violations = sum(1 for r in total_reqs if r["dominance"] > 0)
            calibration_ece = safe_mean([r["ece"] for r in total_reqs if r["ece"] > 0])
        else:
            rollback_rate = 0.0
            dominance_violations = 0
            calibration_ece = 0.0

        # Traffic share
        total_all_requests = len(self.request_timeline)
        traffic_share = (
            requests_total / total_all_requests if total_all_requests > 0 else 0.0
        )

        # Thompson sampling parameters (simplified estimation)
        successes = sum(1 for r in total_reqs if r["success"])
        failures = requests_total - successes
        thompson_alpha = 1.0 + successes
        thompson_beta = 1.0 + failures

        # Confidence interval (Beta distribution approximation)
        if thompson_alpha > 1 and thompson_beta > 1:
            if HAS_SCIPY:
                from scipy.stats import beta

                confidence_interval = (
                    beta.ppf(0.025, thompson_alpha, thompson_beta),
                    beta.ppf(0.975, thompson_alpha, thompson_beta),
                )
            else:
                # Simple approximation
                mean = thompson_alpha / (thompson_alpha + thompson_beta)
                confidence_interval = (max(0, mean - 0.1), min(1, mean + 0.1))
        else:
            confidence_interval = (0.0, 1.0)

        return RealTimeMetrics(
            arm_name=arm_name,
            timestamp=timestamp,
            requests_total=requests_total,
            requests_1min=requests_1min,
            requests_5min=requests_5min,
            success_rate_total=success_rate_total,
            success_rate_1min=success_rate_1min,
            success_rate_5min=success_rate_5min,
            utility_mean=utility_mean,
            utility_trend_5min=utility_trend_5min,
            utility_p95=utility_p95,
            latency_mean=latency_mean,
            latency_p95=latency_p95,
            latency_trend_5min=latency_trend_5min,
            tokens_mean=tokens_mean,
            tokens_reduction_vs_baseline=tokens_reduction_vs_baseline,
            rollback_rate=rollback_rate,
            dominance_violations=dominance_violations,
            calibration_ece=calibration_ece,
            traffic_share=traffic_share,
            confidence_interval=confidence_interval,
            thompson_alpha=thompson_alpha,
            thompson_beta=thompson_beta,
        )

    def _compute_trend(self, values: List[float]) -> float:
        """Compute linear trend slope for a series of values."""
        if len(values) < 2:
            return 0.0

        n = len(values)
        x_values = list(range(n))

        if HAS_SCIPY:
            slope, _, _, _, _ = stats.linregress(x_values, values)
            return slope
        else:
            # Simple linear regression
            x_mean = sum(x_values) / n
            y_mean = sum(values) / n

            numerator = sum(
                (x - x_mean) * (y - y_mean) for x, y in zip(x_values, values)
            )
            denominator = sum((x - x_mean) ** 2 for x in x_values)

            return numerator / denominator if denominator != 0 else 0.0

    def _check_alerts(self, metrics: Dict[str, RealTimeMetrics]):
        """Check for alert conditions and update alert status."""
        current_time = time.time()
        baseline = self.baseline_metrics

        for arm_name, arm_metrics in metrics.items():
            alerts = []
            alert_level = "normal"

            # Check dominance violations (fatal)
            if (
                arm_metrics.dominance_violations
                > self.alert_thresholds["dominance_violations"]
            ):
                alerts.append(
                    f"Dominance violations: {arm_metrics.dominance_violations}"
                )
                alert_level = "fatal"

            # Check rollback rate
            if (
                arm_metrics.rollback_rate
                > self.alert_thresholds["rollback_rate_critical"]
            ):
                alerts.append(
                    f"Critical rollback rate: {arm_metrics.rollback_rate:.2%}"
                )
                alert_level = max(
                    alert_level,
                    "critical",
                    key=lambda x: ["normal", "warning", "critical", "fatal"].index(x),
                )
            elif (
                arm_metrics.rollback_rate
                > self.alert_thresholds["rollback_rate_warning"]
            ):
                alerts.append(f"High rollback rate: {arm_metrics.rollback_rate:.2%}")
                alert_level = max(
                    alert_level,
                    "warning",
                    key=lambda x: ["normal", "warning", "critical", "fatal"].index(x),
                )

            # Check ECE drift (if baseline available)
            if baseline and baseline.calibration_ece > 0:
                ece_drift = arm_metrics.calibration_ece - baseline.calibration_ece
                if ece_drift > self.alert_thresholds["ece_drift_critical"]:
                    alerts.append(f"Critical ECE drift: {ece_drift:+.1%}")
                    alert_level = max(
                        alert_level,
                        "critical",
                        key=lambda x: ["normal", "warning", "critical", "fatal"].index(
                            x
                        ),
                    )
                elif ece_drift > self.alert_thresholds["ece_drift_warning"]:
                    alerts.append(f"ECE drift: {ece_drift:+.1%}")
                    alert_level = max(
                        alert_level,
                        "warning",
                        key=lambda x: ["normal", "warning", "critical", "fatal"].index(
                            x
                        ),
                    )

            # Check utility drop
            if baseline and baseline.utility_mean > 0:
                utility_change = (
                    arm_metrics.utility_mean - baseline.utility_mean
                ) / baseline.utility_mean
                if utility_change < self.alert_thresholds["utility_drop_critical"]:
                    alerts.append(f"Critical utility drop: {utility_change:+.1%}")
                    alert_level = max(
                        alert_level,
                        "critical",
                        key=lambda x: ["normal", "warning", "critical", "fatal"].index(
                            x
                        ),
                    )
                elif utility_change < self.alert_thresholds["utility_drop_warning"]:
                    alerts.append(f"Utility drop: {utility_change:+.1%}")
                    alert_level = max(
                        alert_level,
                        "warning",
                        key=lambda x: ["normal", "warning", "critical", "fatal"].index(
                            x
                        ),
                    )

            # Check latency spikes
            if baseline and baseline.latency_mean > 0:
                latency_ratio = arm_metrics.latency_mean / baseline.latency_mean
                if latency_ratio > self.alert_thresholds["latency_spike_critical"]:
                    alerts.append(
                        f"Critical latency spike: {latency_ratio:.1f}x baseline"
                    )
                    alert_level = max(
                        alert_level,
                        "critical",
                        key=lambda x: ["normal", "warning", "critical", "fatal"].index(
                            x
                        ),
                    )
                elif latency_ratio > self.alert_thresholds["latency_spike_warning"]:
                    alerts.append(f"Latency spike: {latency_ratio:.1f}x baseline")
                    alert_level = max(
                        alert_level,
                        "warning",
                        key=lambda x: ["normal", "warning", "critical", "fatal"].index(
                            x
                        ),
                    )

            # Update metrics with alert information
            arm_metrics.alert_level = alert_level
            arm_metrics.active_alerts = alerts

            # Log critical alerts
            if alert_level in ["critical", "fatal"]:
                self.logger.warning(
                    f"{alert_level.upper()} ALERT - {arm_name}: {'; '.join(alerts)}"
                )

    def compute_promotion_status(
        self, metrics: Dict[str, RealTimeMetrics]
    ) -> Dict[str, PromotionCriteria]:
        """Compute promotion criteria status for treatment arms."""
        promotion_status = {}
        baseline = metrics.get("A0")

        if not baseline or baseline.requests_total < 100:
            # Insufficient baseline data
            return promotion_status

        for arm_name in ["A1", "A2"]:
            arm_metrics = metrics.get(arm_name)
            if not arm_metrics or arm_metrics.requests_total < 100:
                continue

            # Get recent successful requests for statistical analysis
            baseline_utilities = []
            treatment_utilities = []

            cutoff_time = time.time() - 3600  # Last hour for promotion analysis
            recent_requests = self._filter_requests_by_time(cutoff_time)

            for req in recent_requests:
                if req["success"]:
                    if req["arm_name"] == "A0":
                        baseline_utilities.append(req["utility"])
                    elif req["arm_name"] == arm_name:
                        treatment_utilities.append(req["utility"])

            if len(baseline_utilities) < 50 or len(treatment_utilities) < 50:
                continue

            # Compute uplift statistics
            if HAS_SCIPY:
                uplift_stats = self._compute_uplift_statistics_scipy(
                    treatment_utilities, baseline_utilities
                )
            else:
                uplift_stats = self._compute_uplift_statistics_simple(
                    treatment_utilities, baseline_utilities
                )

            # Check criteria
            meets_uplift = uplift_stats["uplift_mean"] >= 0.05  # ≥5%
            meets_confidence = uplift_stats["prob_positive"] >= 0.99  # P(ΔU>0) ≥ 0.99
            meets_safety = (
                arm_metrics.dominance_violations == 0
                and arm_metrics.rollback_rate <= 0.005
                and arm_metrics.alert_level not in ["critical", "fatal"]
            )

            promotion_ready = meets_uplift and meets_confidence and meets_safety

            # Estimate time to promotion (if not ready)
            estimated_time = None
            if not promotion_ready:
                estimated_time = self._estimate_time_to_promotion(
                    uplift_stats, meets_uplift, meets_confidence, meets_safety
                )

            promotion_status[arm_name] = PromotionCriteria(
                arm_name=arm_name,
                timestamp=time.time(),
                uplift_mean=uplift_stats["uplift_mean"],
                uplift_confidence_lower=uplift_stats.get("uplift_ci_lower", 0),
                uplift_confidence_upper=uplift_stats.get("uplift_ci_upper", 0),
                prob_positive=uplift_stats["prob_positive"],
                meets_uplift_threshold=meets_uplift,
                meets_confidence_threshold=meets_confidence,
                meets_safety_requirements=meets_safety,
                promotion_ready=promotion_ready,
                estimated_time_to_promotion=estimated_time,
            )

        return promotion_status

    def _compute_uplift_statistics_scipy(
        self, treatment: List[float], baseline: List[float]
    ) -> Dict[str, Any]:
        """Compute uplift statistics using SciPy."""
        treatment_arr = np.array(treatment)
        baseline_arr = np.array(baseline)

        uplift_mean = np.mean(treatment_arr) - np.mean(baseline_arr)

        # Bootstrap confidence interval
        try:
            from scipy.stats import bootstrap

            def uplift_statistic(t_sample, b_sample):
                return np.mean(t_sample) - np.mean(b_sample)

            combined_data = (treatment_arr, baseline_arr)
            res = bootstrap(
                combined_data, uplift_statistic, n_resamples=2000, random_state=42
            )

            prob_positive = np.mean(res.bootstrap_distribution > 0)

            return {
                "uplift_mean": float(uplift_mean),
                "uplift_ci_lower": float(res.confidence_interval.low),
                "uplift_ci_upper": float(res.confidence_interval.high),
                "prob_positive": float(prob_positive),
            }

        except Exception:
            # Fallback to simple method
            return self._compute_uplift_statistics_simple(treatment, baseline)

    def _compute_uplift_statistics_simple(
        self, treatment: List[float], baseline: List[float]
    ) -> Dict[str, Any]:
        """Compute uplift statistics using simple methods."""
        treatment_mean = sum(treatment) / len(treatment)
        baseline_mean = sum(baseline) / len(baseline)
        uplift_mean = treatment_mean - baseline_mean

        # Simple t-test approximation for P(ΔU > 0)
        treatment_var = sum((x - treatment_mean) ** 2 for x in treatment) / (
            len(treatment) - 1
        )
        baseline_var = sum((x - baseline_mean) ** 2 for x in baseline) / (
            len(baseline) - 1
        )

        pooled_se = math.sqrt(
            treatment_var / len(treatment) + baseline_var / len(baseline)
        )

        if pooled_se > 0:
            t_stat = uplift_mean / pooled_se
            prob_positive = 0.5 + 0.5 * math.tanh(t_stat)
        else:
            prob_positive = 0.5

        return {"uplift_mean": uplift_mean, "prob_positive": prob_positive}

    def _estimate_time_to_promotion(
        self,
        uplift_stats: Dict[str, Any],
        meets_uplift: bool,
        meets_confidence: bool,
        meets_safety: bool,
    ) -> Optional[float]:
        """Estimate time to promotion based on current trends."""
        if meets_safety and meets_uplift and meets_confidence:
            return 0.0

        if not meets_safety:
            return None  # Cannot estimate if safety issues

        # Rough estimation based on current progress
        current_uplift = uplift_stats["uplift_mean"]
        current_confidence = uplift_stats["prob_positive"]

        target_uplift = 0.05
        target_confidence = 0.99

        hours_needed = 0.0

        if not meets_uplift:
            uplift_gap = target_uplift - current_uplift
            hours_needed = max(hours_needed, uplift_gap * 20)  # Rough estimate

        if not meets_confidence:
            confidence_gap = target_confidence - current_confidence
            hours_needed = max(hours_needed, confidence_gap * 10)  # Rough estimate

        return min(hours_needed, 24.0)  # Cap at 24 hours

    def print_dashboard(
        self,
        metrics: Dict[str, RealTimeMetrics],
        promotion_status: Dict[str, PromotionCriteria],
    ):
        """Print formatted real-time dashboard."""

        # Clear screen
        os.system("clear" if os.name == "posix" else "cls")

        current_time = time.time()
        timestamp_str = datetime.fromtimestamp(current_time).strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        print("=" * 100)
        print(
            f"{Fore.CYAN}{Style.BRIGHT}🚀 V9 P4 REAL-TIME CANARY MONITOR{Style.RESET_ALL}"
        )
        print("=" * 100)
        print(
            f"{Fore.WHITE}📊 Time: {timestamp_str} | Refresh: {self.refresh_seconds}s | Total Requests: {len(self.request_timeline):,}{Style.RESET_ALL}"
        )

        # Alert Summary
        critical_alerts = sum(
            1 for m in metrics.values() if m.alert_level in ["critical", "fatal"]
        )
        if critical_alerts > 0:
            print(
                f"\n{Back.RED}{Fore.WHITE}{Style.BRIGHT}🚨 {critical_alerts} CRITICAL ALERTS ACTIVE 🚨{Style.RESET_ALL}"
            )

        # Arm Performance Table
        print(
            f"\n{Fore.GREEN}{Style.BRIGHT}🎯 ARM PERFORMANCE DASHBOARD{Style.RESET_ALL}"
        )
        print("-" * 100)

        # Table header
        print(
            f"{'Arm':<4} {'Reqs':<6} {'Success':<8} {'Utility':<8} {'Trend':<8} {'Latency':<8} {'Tokens':<8} {'Traffic':<8} {'Alerts':<20}"
        )
        print("-" * 100)

        # Sort arms: A0 first, then by utility
        sorted_arms = sorted(
            metrics.items(), key=lambda x: (x[0] != "A0", -x[1].utility_mean)
        )

        for arm_name, arm_metrics in sorted_arms:
            # Color coding based on alert level
            if arm_metrics.alert_level == "fatal":
                color = f"{Back.RED}{Fore.WHITE}"
            elif arm_metrics.alert_level == "critical":
                color = f"{Fore.RED}{Style.BRIGHT}"
            elif arm_metrics.alert_level == "warning":
                color = f"{Fore.YELLOW}"
            else:
                color = f"{Fore.GREEN}"

            # Format metrics
            reqs = f"{arm_metrics.requests_total:,}"
            success = f"{arm_metrics.success_rate_total:.1%}"
            utility = f"{arm_metrics.utility_mean:.4f}"

            # Utility trend arrow
            if arm_metrics.utility_trend_5min > 0.001:
                trend = f"{Fore.GREEN}↗{arm_metrics.utility_trend_5min:+.3f}{Style.RESET_ALL}"
            elif arm_metrics.utility_trend_5min < -0.001:
                trend = (
                    f"{Fore.RED}↘{arm_metrics.utility_trend_5min:+.3f}{Style.RESET_ALL}"
                )
            else:
                trend = f"→ {arm_metrics.utility_trend_5min:+.3f}"

            latency = f"{arm_metrics.latency_mean:.0f}ms"
            tokens = f"{arm_metrics.tokens_mean:.0f}"
            traffic = f"{arm_metrics.traffic_share:.1%}"

            # Alert summary
            if arm_metrics.active_alerts:
                alert_summary = f"{len(arm_metrics.active_alerts)} alerts"
            else:
                alert_summary = "✓"

            print(
                f"{color}{arm_name:<4}{Style.RESET_ALL} {reqs:<6} {success:<8} {utility:<8} {trend:<15} {latency:<8} {tokens:<8} {traffic:<8} {alert_summary:<20}"
            )

        # Performance Comparison (vs A0 baseline)
        if "A0" in metrics:
            baseline = metrics["A0"]
            print(
                f"\n{Fore.BLUE}{Style.BRIGHT}📈 PERFORMANCE vs BASELINE (A0){Style.RESET_ALL}"
            )
            print("-" * 60)

            for arm_name in ["A1", "A2"]:
                if arm_name in metrics:
                    arm = metrics[arm_name]

                    if baseline.utility_mean > 0:
                        utility_change = (
                            (arm.utility_mean - baseline.utility_mean)
                            / baseline.utility_mean
                        ) * 100
                        utility_color = Fore.GREEN if utility_change > 0 else Fore.RED
                    else:
                        utility_change = 0
                        utility_color = Fore.WHITE

                    if baseline.tokens_mean > 0:
                        token_reduction = (
                            (baseline.tokens_mean - arm.tokens_mean)
                            / baseline.tokens_mean
                        ) * 100
                        token_color = Fore.GREEN if token_reduction > 0 else Fore.RED
                    else:
                        token_reduction = 0
                        token_color = Fore.WHITE

                    if baseline.latency_mean > 0:
                        latency_change = (
                            (arm.latency_mean - baseline.latency_mean)
                            / baseline.latency_mean
                        ) * 100
                        latency_color = Fore.GREEN if latency_change < 0 else Fore.RED
                    else:
                        latency_change = 0
                        latency_color = Fore.WHITE

                    print(
                        f"  {arm_name}: "
                        f"Utility {utility_color}{utility_change:+.1f}%{Style.RESET_ALL}, "
                        f"Tokens {token_color}{token_reduction:+.1f}%{Style.RESET_ALL}, "
                        f"Latency {latency_color}{latency_change:+.1f}%{Style.RESET_ALL}"
                    )

        # Promotion Status
        if promotion_status:
            print(
                f"\n{Fore.MAGENTA}{Style.BRIGHT}🏆 PROMOTION CRITERIA STATUS{Style.RESET_ALL}"
            )
            print("-" * 80)

            for arm_name, promo in promotion_status.items():
                status_color = Fore.GREEN if promo.promotion_ready else Fore.YELLOW
                ready_text = "READY ✅" if promo.promotion_ready else "NOT READY ⏳"

                print(f"  {status_color}{arm_name}: {ready_text}{Style.RESET_ALL}")
                print(
                    f"    Uplift: {promo.uplift_mean:+.1%} {'✅' if promo.meets_uplift_threshold else '❌'} (need ≥5%)"
                )
                print(
                    f"    P(ΔU>0): {promo.prob_positive:.3f} {'✅' if promo.meets_confidence_threshold else '❌'} (need ≥0.99)"
                )
                print(
                    f"    Safety: {'✅' if promo.meets_safety_requirements else '❌'} (no violations)"
                )

                if promo.estimated_time_to_promotion:
                    print(
                        f"    Est. time to promotion: {promo.estimated_time_to_promotion:.1f}h"
                    )

        # Thompson Sampling Status
        print(
            f"\n{Fore.CYAN}{Style.BRIGHT}🎲 THOMPSON SAMPLING STATUS{Style.RESET_ALL}"
        )
        print("-" * 60)

        for arm_name, arm_metrics in sorted_arms:
            posterior_mean = arm_metrics.thompson_alpha / (
                arm_metrics.thompson_alpha + arm_metrics.thompson_beta
            )
            ci_lower, ci_upper = arm_metrics.confidence_interval

            print(
                f"  {arm_name}: μ={posterior_mean:.3f}, CI=[{ci_lower:.3f}, {ci_upper:.3f}], "
                f"α={arm_metrics.thompson_alpha:.1f}, β={arm_metrics.thompson_beta:.1f}"
            )

        # Active Alerts Detail
        active_alerts = [
            (name, metrics)
            for name, metrics in metrics.items()
            if metrics.active_alerts
        ]
        if active_alerts:
            print(f"\n{Fore.RED}{Style.BRIGHT}🚨 ACTIVE ALERTS{Style.RESET_ALL}")
            print("-" * 60)

            for arm_name, arm_metrics in active_alerts:
                print(
                    f"  {Fore.RED}{arm_name} ({arm_metrics.alert_level.upper()}){Style.RESET_ALL}:"
                )
                for alert in arm_metrics.active_alerts:
                    print(f"    • {alert}")

        print("=" * 100)
        print(f"{Fore.WHITE}💡 Press Ctrl+C to exit monitor{Style.RESET_ALL}")

    def run_monitor(self):
        """Run the real-time monitoring loop."""
        self.logger.info(
            f"Starting real-time monitor - refresh every {self.refresh_seconds}s"
        )

        try:
            while True:
                # Scan for new data
                new_files = self.scan_canary_files()
                if new_files:
                    total_new = sum(new_files.values())
                    self.logger.debug(
                        f"Processed {total_new} new entries from {len(new_files)} files"
                    )

                # Compute current metrics
                metrics = self.compute_real_time_metrics()
                promotion_status = self.compute_promotion_status(metrics)

                # Update stored references
                self.arm_metrics = metrics
                self.promotion_status = promotion_status

                # Display dashboard
                self.print_dashboard(metrics, promotion_status)

                # Wait for next refresh
                time.sleep(self.refresh_seconds)

        except KeyboardInterrupt:
            print(f"\n{Fore.YELLOW}Monitor stopped by user{Style.RESET_ALL}")
        except Exception as e:
            self.logger.error(f"Monitor error: {e}")
            raise


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="V9 P4 Real-time Canary Monitor")
    parser.add_argument(
        "--canary-dir",
        default="artifacts/canary/P4",
        help="Directory containing canary results",
    )
    parser.add_argument(
        "--refresh",
        type=float,
        default=5.0,
        help="Dashboard refresh interval in seconds (default: 5.0)",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level",
    )

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    # Check if canary directory exists
    canary_dir = Path(args.canary_dir)
    if not canary_dir.exists():
        print(f"❌ Canary directory not found: {canary_dir}")
        print(
            "   Make sure P4 canary orchestrator is running and outputting to this directory"
        )
        return 1

    try:
        # Initialize and run monitor
        monitor = RealTimeCanaryMonitor(str(canary_dir), args.refresh)
        monitor.run_monitor()
        return 0

    except Exception as e:
        print(f"❌ Monitor failed: {e}")
        logging.getLogger(__name__).exception("Detailed error information:")
        return 1


if __name__ == "__main__":
    exit(main())
